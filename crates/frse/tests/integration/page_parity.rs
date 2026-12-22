use std::ops::{Bound, ControlFlow};

use frse::{
    AnchorMode, CodecConfig, DecodeOptions, EncodeInput, FrseBuf, FrseCodec, FrseError, FrsePage,
    ResidualMode, WholeDictView,
};

// Normative FRSE v1 header flag bits (see `docs/WIRE_FORMAT.md`).
const FLAG_HAS_CONST_PREFIX: u16 = 1 << 10;
const FLAG_SORTED_UNIQUE: u16 = 1 << 11;
const FLAG_CONST_PREFIX_ALLOWS_EMPTY: u16 = 1 << 13;

// Normative FRSE v1 section directory slot indices (see `docs/WIRE_FORMAT.md`).
const SLOT_DICT_PAGE: u8 = 1;
const SLOT_SYMBOL_TABLE: u8 = 1;
const SLOT_RESIDUALS: u8 = 7;

fn wire_flags(wire: &[u8]) -> u16 {
    u16::from_le_bytes([wire[6], wire[7]])
}

fn dict_page_wire(wire: &[u8]) -> &[u8] {
    let (off, len) = crate::section_span(wire, SLOT_DICT_PAGE).expect("DICT_PAGE section");
    &wire[off..off + len]
}

fn symbol_table_wire(wire: &[u8]) -> &[u8] {
    let (off, len) = crate::section_span(wire, SLOT_SYMBOL_TABLE).expect("SYMBOL_TABLE section");
    &wire[off..off + len]
}

fn utf8_char_len(bytes: &[u8]) -> usize {
    let first = bytes[0];
    if first < 0x80 {
        return 1;
    }
    let width = match first {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 1,
    };
    if bytes.len() >= width && std::str::from_utf8(&bytes[..width]).is_ok() {
        width
    } else {
        1
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LikeTok {
    AnySeq,
    AnyChar,
    Byte(u8),
}

fn like_matches_ref(haystack: &[u8], pattern: &[u8], ignore_ascii_case: bool) -> bool {
    let mut tokens = Vec::with_capacity(pattern.len());
    let mut it = pattern.iter().copied();
    while let Some(b) = it.next() {
        let tok = match b {
            b'%' => {
                if tokens.last() == Some(&LikeTok::AnySeq) {
                    continue;
                }
                LikeTok::AnySeq
            }
            b'_' => LikeTok::AnyChar,
            b'\\' => LikeTok::Byte(it.next().unwrap_or(b'\\')),
            other => LikeTok::Byte(other),
        };
        tokens.push(tok);
    }

    let n = haystack.len();
    let mut dp = vec![false; n + 1];
    let mut next = vec![false; n + 1];
    dp[0] = true;
    for (ti, &tok) in tokens.iter().enumerate() {
        next.fill(false);
        match tok {
            LikeTok::AnySeq => {
                if matches!(tokens.get(ti + 1), Some(LikeTok::AnyChar)) {
                    for start in 0..=n {
                        if dp[start] && !next[start] {
                            let mut k = start;
                            next[k] = true;
                            while k < n {
                                k += utf8_char_len(&haystack[k..]);
                                if next[k] {
                                    break;
                                }
                                next[k] = true;
                            }
                        }
                    }
                } else {
                    let mut seen = false;
                    for j in 0..=n {
                        seen |= dp[j];
                        next[j] = seen;
                    }
                }
            }
            LikeTok::AnyChar => {
                for j in 0..n {
                    if dp[j] {
                        let step = utf8_char_len(&haystack[j..]);
                        next[j + step] = true;
                    }
                }
            }
            LikeTok::Byte(expected) => {
                for j in 0..n {
                    if dp[j] {
                        let eq = if ignore_ascii_case {
                            haystack[j].eq_ignore_ascii_case(&expected)
                        } else {
                            haystack[j] == expected
                        };
                        if eq {
                            next[j + 1] = true;
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    dp[n]
}

struct RefRows<'a> {
    rows: &'a [&'a [u8]],
    validity: Option<&'a [u8]>,
}

impl<'a> RefRows<'a> {
    fn row_count(&self) -> u32 {
        u32::try_from(self.rows.len()).expect("row count fits u32")
    }

    fn is_valid(&self, i: usize) -> bool {
        self.validity
            .is_none_or(|bm| (bm[i / 8] >> (i % 8)) & 1 != 0)
    }

    fn opt(&self, i: usize) -> Option<&'a [u8]> {
        self.is_valid(i).then_some(self.rows[i])
    }

    fn total_raw_bytes(&self) -> u32 {
        self.rows
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.is_valid(i))
            .map(|(_, r)| u32::try_from(r.len()).expect("row len fits u32"))
            .sum()
    }

    fn is_ascii(&self) -> bool {
        self.rows
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.is_valid(i))
            .all(|(_, r)| r.is_ascii())
    }

    fn has_nulls(&self) -> bool {
        (0..self.rows.len()).any(|i| !self.is_valid(i))
    }

    fn decode_all(&self) -> (Vec<u8>, Vec<u32>) {
        let mut data = Vec::new();
        let mut offs = Vec::with_capacity(self.rows.len() + 1);
        offs.push(0u32);
        for i in 0..self.rows.len() {
            if let Some(r) = self.opt(i) {
                data.extend_from_slice(r);
            }
            offs.push(u32::try_from(data.len()).expect("offset fits u32"));
        }
        (data, offs)
    }

    fn decode_range(&self, r: std::ops::Range<u32>) -> (Vec<u8>, Vec<u32>) {
        let mut data = Vec::new();
        let mut offs = Vec::with_capacity((r.end - r.start) as usize + 1);
        offs.push(0u32);
        for i in r.start as usize..r.end as usize {
            if let Some(row) = self.opt(i) {
                data.extend_from_slice(row);
            }
            offs.push(u32::try_from(data.len()).expect("offset fits u32"));
        }
        (data, offs)
    }

    fn validity_range(&self, r: std::ops::Range<u32>) -> (bool, Vec<u8>) {
        let len = (r.end - r.start) as usize;
        let mut has_nulls = false;
        let mut out = vec![0u8; len.div_ceil(8)];
        for (dst, src) in (r.start as usize..r.end as usize).enumerate() {
            if self.is_valid(src) {
                out[dst / 8] |= 1u8 << (dst % 8);
            } else {
                has_nulls = true;
            }
        }
        if !has_nulls {
            out.clear();
        }
        (has_nulls, out)
    }

    fn decode_indices(&self, indices: &[u32]) -> (Vec<u8>, Vec<u32>) {
        let mut data = Vec::new();
        let mut offs = Vec::with_capacity(indices.len() + 1);
        offs.push(0u32);
        for &idx in indices {
            if let Some(row) = self.opt(idx as usize) {
                data.extend_from_slice(row);
            }
            offs.push(u32::try_from(data.len()).expect("offset fits u32"));
        }
        (data, offs)
    }

    fn decode_mask(&self, mask: &[u64]) -> (Vec<u8>, Vec<u32>) {
        let mut data = Vec::new();
        let mut offs = vec![0u32];
        for i in 0..self.rows.len() {
            if (mask[i / 64] >> (i % 64)) & 1 != 0 {
                if let Some(row) = self.opt(i) {
                    data.extend_from_slice(row);
                }
                offs.push(u32::try_from(data.len()).expect("offset fits u32"));
            }
        }
        (data, offs)
    }

    fn min_max(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        let mut min: Option<&[u8]> = None;
        let mut max: Option<&[u8]> = None;
        for i in 0..self.rows.len() {
            if let Some(r) = self.opt(i) {
                min = Some(min.map_or(r, |m| m.min(r)));
                max = Some(max.map_or(r, |m| m.max(r)));
            }
        }
        min.zip(max).map(|(lo, hi)| (lo.to_vec(), hi.to_vec()))
    }

    fn filter_bitmap(&self, mask: Option<&[u64]>, pred: impl Fn(&[u8]) -> bool) -> Vec<u64> {
        let mut out = vec![0u64; self.rows.len().div_ceil(64)];
        for i in 0..self.rows.len() {
            if mask.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0)
                && self.opt(i).is_some_and(&pred)
            {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        out
    }

    fn is_null_bitmap(&self) -> Vec<u64> {
        let mut out = vec![0u64; self.rows.len().div_ceil(64)];
        for i in 0..self.rows.len() {
            if !self.is_valid(i) {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        out
    }
}

fn contains_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn assert_decode_parity(expected: &RefRows<'_>, page: FrsePage<'_>) {
    let (b_data, b_offs) = expected.decode_all();
    let (mut p_data, mut p_offs) = (Vec::new(), Vec::new());
    page.decode().all(&mut p_data, &mut p_offs);
    assert_eq!(p_data, b_data, "decode().all data mismatch");
    assert_eq!(p_offs, b_offs, "decode().all offsets mismatch");

    let mut into_data = vec![0u8; page.total_raw_bytes() as usize];
    let mut into_offs = vec![0u32; page.row_count() as usize + 1];
    let n = page
        .decode()
        .all_into(&mut into_data, &mut into_offs)
        .expect("all_into");
    assert_eq!(n, page.total_raw_bytes());
    assert_eq!(into_data, b_data);
    assert_eq!(into_offs, b_offs);

    let rc = expected.row_count();
    if rc == 0 {
        return;
    }
    let mid = rc / 2;
    for r in [0..rc, 0..mid, mid..rc, (rc / 4)..(rc * 3 / 4).max(rc / 4)] {
        let (r_data, r_offs) = expected.decode_range(r.clone());
        page.decode()
            .range(r.clone(), &mut p_data, &mut p_offs)
            .expect("page range");
        assert_eq!(p_data, r_data);
        assert_eq!(p_offs, r_offs);

        let (bh, b_val) = expected.validity_range(r.clone());
        let mut p_val = Vec::new();
        let ph = page.decode().validity_range(r, &mut p_val).expect("p val");
        assert_eq!(ph, bh);
        assert_eq!(p_val, b_val);
    }

    let gather: Vec<u32> = [0, rc - 1, mid, rc / 3, (rc * 2) / 3]
        .into_iter()
        .filter(|&i| i < rc)
        .collect();
    let (i_data, i_offs) = expected.decode_indices(&gather);
    page.decode()
        .indices(&gather, &mut p_data, &mut p_offs)
        .expect("page indices");
    assert_eq!(p_data, i_data);
    assert_eq!(p_offs, i_offs);

    assert_row_random_access_parity(expected, page, &gather);
}

fn assert_row_random_access_parity(expected: &RefRows<'_>, page: FrsePage<'_>, gather: &[u32]) {
    let mut p_row = Vec::new();
    for &row_id in gather {
        let exp = expected.opt(row_id as usize);
        let pv = page.decode().row(row_id, &mut p_row).expect("p row");
        assert_eq!(pv, exp.is_some());
        assert_eq!(p_row.as_slice(), exp.unwrap_or(&[]));
        assert_eq!(
            page.rows().is_valid(row_id).expect("is_valid"),
            exp.is_some()
        );
        let blen = page.rows().byte_len(row_id).expect("byte_len");
        assert_eq!(blen as usize, exp.map_or(0, <[u8]>::len));
        let mut exact = vec![0u8; blen as usize];
        let got = page
            .decode()
            .row_into(row_id, &mut exact)
            .expect("row_into");
        if pv {
            assert_eq!(got, Some(blen));
            assert_eq!(exact, p_row);
        } else {
            assert_eq!(got, None);
        }
    }
}

fn assert_needle_filter_parity(
    expected: &RefRows<'_>,
    page: FrsePage<'_>,
    sel_mask: &[u64],
    needle: &[u8],
) {
    let mut p_hits = Vec::new();

    page.filter().eq(needle, &mut p_hits).expect("p eq");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| r == needle),
        "eq({needle:?})"
    );
    if p_hits.iter().any(|&w| w != 0) {
        assert!(page.prune().might_contain(needle));
    }

    page.filter()
        .with_selection_mask(sel_mask)
        .eq(needle, &mut p_hits)
        .expect("p eq mask");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(Some(sel_mask), |r| r == needle)
    );

    page.filter().ne(needle, &mut p_hits).expect("p ne");
    assert_eq!(p_hits, expected.filter_bitmap(None, |r| r != needle));

    page.filter()
        .ignore_ascii_case()
        .eq(needle, &mut p_hits)
        .expect("p eq ci");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| r.eq_ignore_ascii_case(needle))
    );

    page.filter().lt(needle, &mut p_hits).expect("p lt");
    assert_eq!(p_hits, expected.filter_bitmap(None, |r| r < needle));
    page.filter().le(needle, &mut p_hits).expect("p le");
    assert_eq!(p_hits, expected.filter_bitmap(None, |r| r <= needle));
    page.filter().gt(needle, &mut p_hits).expect("p gt");
    assert_eq!(p_hits, expected.filter_bitmap(None, |r| r > needle));
    page.filter().ge(needle, &mut p_hits).expect("p ge");
    assert_eq!(p_hits, expected.filter_bitmap(None, |r| r >= needle));

    assert_substr_filter_parity(expected, page, needle);
}

fn assert_substr_filter_parity(expected: &RefRows<'_>, page: FrsePage<'_>, needle: &[u8]) {
    let mut p_hits = Vec::new();

    page.filter()
        .starts_with(needle, &mut p_hits)
        .expect("p sw");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| r.starts_with(needle))
    );
    if p_hits.iter().any(|&w| w != 0) {
        assert!(page.prune().might_contain_prefix(needle));
    }

    page.filter()
        .ignore_ascii_case()
        .starts_with(needle, &mut p_hits)
        .expect("p sw ci");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| {
            r.len() >= needle.len() && r[..needle.len()].eq_ignore_ascii_case(needle)
        })
    );

    page.filter().ends_with(needle, &mut p_hits).expect("p ew");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| r.ends_with(needle))
    );

    page.filter()
        .ignore_ascii_case()
        .ends_with(needle, &mut p_hits)
        .expect("p ew ci");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| {
            r.len() >= needle.len() && r[r.len() - needle.len()..].eq_ignore_ascii_case(needle)
        })
    );

    page.filter()
        .contains(needle, &mut p_hits)
        .expect("p contains");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| {
            needle.is_empty() || r.windows(needle.len()).any(|w| w == needle)
        }),
        "contains({needle:?})"
    );

    page.filter()
        .ignore_ascii_case()
        .contains(needle, &mut p_hits)
        .expect("p contains ci");
    assert_eq!(
        p_hits,
        expected.filter_bitmap(None, |r| contains_ci(r, needle)),
        "contains_ci({needle:?})"
    );

    let rc = expected.row_count();
    if rc > 0 {
        for r in [0, rc / 2, rc - 1] {
            assert_eq!(
                page.rows().eq(r, needle).expect("p row eq"),
                expected.opt(r as usize) == Some(needle),
            );
        }
    }
}

fn assert_between_in_like_parity(
    expected: &RefRows<'_>,
    page: FrsePage<'_>,
    needles: &[&[u8]],
    like_patterns: &[&[u8]],
) {
    let mut p_hits = Vec::new();
    if needles.len() >= 2 {
        let (lo, hi) = if needles[0] <= needles[1] {
            (needles[0], needles[1])
        } else {
            (needles[1], needles[0])
        };
        for (lb, ub) in [
            (Bound::Included(lo), Bound::Included(hi)),
            (Bound::Excluded(lo), Bound::Excluded(hi)),
            (Bound::Included(lo), Bound::Excluded(hi)),
        ] {
            page.filter()
                .between(lb, ub, &mut p_hits)
                .expect("p between");
            let want = expected.filter_bitmap(None, |r| {
                let lo_ok = match lb {
                    Bound::Included(b) => r >= b,
                    Bound::Excluded(b) => r > b,
                    Bound::Unbounded => true,
                };
                let hi_ok = match ub {
                    Bound::Included(b) => r <= b,
                    Bound::Excluded(b) => r < b,
                    Bound::Unbounded => true,
                };
                lo_ok && hi_ok
            });
            assert_eq!(p_hits, want);
            if p_hits.iter().any(|&w| w != 0) {
                assert!(page.prune().might_contain_range(lb, ub));
            }
        }
        page.filter().in_values(needles, &mut p_hits).expect("p in");
        assert_eq!(
            p_hits,
            expected.filter_bitmap(None, |r| needles.contains(&r))
        );
    }
    for &pat in like_patterns {
        page.filter().like(pat, &mut p_hits).expect("p like");
        assert_eq!(
            p_hits,
            expected.filter_bitmap(None, |r| like_matches_ref(r, pat, false))
        );
        if p_hits.iter().any(|&w| w != 0) {
            assert!(page.prune().might_contain_like(pat));
        }
        page.filter()
            .ignore_ascii_case()
            .like(pat, &mut p_hits)
            .expect("p ilike");
        assert_eq!(
            p_hits,
            expected.filter_bitmap(None, |r| like_matches_ref(r, pat, true))
        );
    }
}

fn assert_full_parity(
    rows: &[&[u8]],
    validity: Option<&[u8]>,
    config: CodecConfig,
    needles: &[&[u8]],
    like_patterns: &[&[u8]],
) -> FrseBuf<Vec<u8>> {
    let expected = RefRows { rows, validity };
    let codec = FrseCodec::with_config(config);
    let input = match validity {
        Some(v) => EncodeInput::slices(rows).with_validity(v),
        None => EncodeInput::slices(rows),
    };
    let buf = codec.encode_with(input).expect("FrseBuf encode");
    let wire = buf.as_bytes();
    let page_trusted = FrsePage::open_trusted(wire).expect("open_trusted");
    let page = FrsePage::open(wire, &DecodeOptions::new()).expect("open");
    if config.checksum() {
        page_trusted.verify_checksum().expect("crc");
        assert_eq!(
            FrsePage::open(wire, &DecodeOptions::new().with_require_checksum(true))
                .expect("crc")
                .row_count(),
            expected.row_count()
        );
    } else {
        assert!(matches!(
            page_trusted.verify_checksum(),
            Err(FrseError::MissingChecksum)
        ));
        assert!(matches!(
            FrsePage::open(wire, &DecodeOptions::new().with_require_checksum(true)),
            Err(FrseError::MissingChecksum)
        ));
    }
    assert_eq!(page_trusted.row_count(), expected.row_count());
    assert_eq!(page.total_raw_bytes(), expected.total_raw_bytes());
    assert_eq!(page.is_ascii(), expected.is_ascii());
    assert_eq!(page.has_nulls(), expected.has_nulls());
    assert_eq!(page.wire_bytes(), wire);

    assert_decode_parity(&expected, page);
    assert_eq!(page.compute_min_max(), expected.min_max());

    let words = (expected.row_count() as usize).div_ceil(64);
    let sel_mask: Vec<u64> = (0..words)
        .map(|w| {
            if w % 2 == 0 {
                0xAAAA_AAAA_AAAA_AAAA
            } else {
                0x5555_5555_5555_5555
            }
        })
        .collect();
    let mut p_hits = Vec::new();
    page.filter().is_null(&mut p_hits).expect("p is_null");
    assert_eq!(p_hits, expected.is_null_bitmap());
    page.filter()
        .is_not_null(&mut p_hits)
        .expect("p is_not_null");
    assert_eq!(p_hits, expected.filter_bitmap(None, |_| true));

    let (b_data, b_offs) = expected.decode_mask(&sel_mask);
    let (mut p_data, mut p_offs) = (Vec::new(), Vec::new());
    page.decode()
        .mask(&sel_mask, &mut p_data, &mut p_offs)
        .expect("p mask");
    assert_eq!(p_data, b_data);
    assert_eq!(p_offs, b_offs);

    for &needle in needles {
        assert_needle_filter_parity(&expected, page, &sel_mask, needle);
    }
    assert_between_in_like_parity(&expected, page, needles, like_patterns);
    buf
}

#[test]
fn parity_empty_all_null_and_all_empty_strings() {
    let cfg = CodecConfig::default().with_checksum(true);
    let empty: &[&[u8]] = &[];
    let b0 = assert_full_parity(empty, None, cfg, &[b"", b"a"], &[b"%", b"a%"]);
    assert_eq!(b0.as_page().row_count(), 0);
    assert!(b0.as_page().is_empty());

    let nulls: Vec<&[u8]> = vec![b"ignored"; 130];
    let null_bm = vec![0u8; 130usize.div_ceil(8)];
    let b_null = assert_full_parity(&nulls, Some(&null_bm), cfg, &[b"", b"ignored"], &[b"%"]);
    assert!(b_null.as_page().all_null());
    assert!(b_null.as_page().has_nulls());
    assert_eq!(b_null.as_page().validity_bitmap(), None);

    let empties: Vec<&[u8]> = vec![b""; 130];
    let mut partial_bm = vec![0xFFu8; 130usize.div_ceil(8)];
    partial_bm[0] = 0b1010_1010;
    partial_bm[16] = 0b0000_0011;
    let b_emp = assert_full_parity(&empties, Some(&partial_bm), cfg, &[b"", b"x"], &[b"", b"%"]);
    assert!(!b_emp.as_page().all_null());
    assert!(b_emp.as_page().has_nulls());
}

#[test]
fn parity_whole_dictionary_and_whole_dict_view() {
    let pool = [
        b"0x6872a00000000000000000000000000000000001".as_slice(),
        b"0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
        b"0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
        b"0xdac17f958d2ee523a2206206994597c13d831ec7",
        b"0xdeadbeef0000000000000000000000000000cafe",
    ];
    let rows: Vec<&[u8]> = (0..300).map(|i| pool[i % pool.len()]).collect();
    let mut validity = vec![0xFFu8; 300usize.div_ceil(8)];
    validity[0] &= !0b0000_0101;
    validity[10] &= !0b0010_0000;
    validity[37] = 0b0000_1111;

    let buf = assert_full_parity(
        &rows,
        Some(&validity),
        CodecConfig::default().with_checksum(true),
        &[
            pool[0],
            pool[2],
            b"0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
            b"0x7A250D5630B4CF539739DF2C5DACB4C659F2488D",
            b"not-present",
            b"0xa0b8",
            b"606eb48",
        ],
        &[
            b"0x7a25%",
            b"%eb48",
            b"%df2c5dacb4c659f2488%",
            b"0x____0d%88d",
        ],
    );
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);
    let wd = page.whole_dictionary().expect("WholeDictView");
    assert_eq!(wd.row_count(), 300);
    if let (Some(flat_range), Some(dict_data)) = (wd.flat_bytes_range(), wd.dictionary_data()) {
        assert_eq!(&page.wire_bytes()[flat_range], dict_data);
    }

    let mut ids_u32 = vec![0u32; 300];
    let mut ids_u8 = vec![0u8; 300];
    let mut ids_u16 = vec![0u16; 300];
    wd.unpack_ids_range(0..300, &mut ids_u32).expect("u32");
    wd.unpack_ids_u8_range(0..300, &mut ids_u8).expect("u8");
    wd.unpack_ids_u16_range(0..300, &mut ids_u16).expect("u16");
    for i in 0u32..300 {
        let idx = i as usize;
        assert_eq!(ids_u32[idx], wd.id_at(i).expect("id_at"));
        assert_eq!(u32::from(ids_u8[idx]), ids_u32[idx]);
        assert_eq!(u32::from(ids_u16[idx]), ids_u32[idx]);
    }
    let mut chunked = Vec::new();
    let flow = wd
        .try_for_each_id_chunk(10..260, |chunk| {
            chunked.extend_from_slice(chunk);
            ControlFlow::<()>::Continue(())
        })
        .expect("chunks");
    assert!(matches!(flow, ControlFlow::Continue(())));
    assert_eq!(chunked, &ids_u32[10..260]);
}

#[test]
fn parity_direct_symbol_u8_u12_and_long_needle_nfa_prefilter() {
    let target_addr = "a0b86991c6218b36c1d19d4a2e9eb0ce3606eb48";
    let near_miss = "a0b86991c6218b36c1d19d4a2e9eb0ce99999999";
    let storage: Vec<String> = (0u32..400)
        .map(|i| match i % 20 {
            3 => format!("tx_calldata_transfer_to_{target_addr}_amount_{i:08x}_ok"),
            7 => format!("tx_calldata_transfer_to_{near_miss}_amount_{i:08x}_ok"),
            11 => format!(
                "tx_calldata_APPROVE_TO_{}_amount_{i:08x}_ok",
                target_addr.to_uppercase()
            ),
            _ => format!(
                "tx_calldata_swap_exact_tokens_for_eth_route_{:04}_nonce_{:08x}_user_{:06}",
                i % 37,
                i * 7919,
                i * 13
            ),
        })
        .collect();
    let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();

    for cfg in [crate::test_config(256, 2), CodecConfig::default()] {
        let buf = assert_full_parity(
            &rows,
            None,
            cfg,
            &[
                target_addr.as_bytes(),
                near_miss.as_bytes(),
                b"transfer_to_",
                b"APPROVE_TO_",
                b"_amount_",
                b"nonexistent_long_needle_exceeding_sixteen_bytes_xyz",
            ],
            &[
                b"%a0b86991c6218b36c1d19d4a2e9eb0ce3606eb48%",
                b"tx_calldata_transfer%ok",
                b"tx_calldata_%_nonce_%_user_%",
                b"tx_calldata_swap_exact_tokens_for_eth_route_____%",
            ],
        );
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Symbol);
    }
}

#[test]
fn parity_radix_skeleton_and_nibble16() {
    let mut uuids: Vec<String> = (0u32..260)
        .map(|i| {
            let a = i.wrapping_mul(2_654_435_761);
            let b = i.wrapping_mul(2_246_822_519);
            format!(
                "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
                a,
                b & 0xFFFF,
                (a >> 16) & 0x0FFF,
                (b >> 16) & 0x0FFF,
                (u64::from(a) << 16) | u64::from(b & 0xFFFF)
            )
        })
        .collect();
    uuids[10] = "EXCEPTION-NOT-A-UUID-ROW!".to_string();
    uuids[199] = "ANOTHER_EXCEPTION".to_string();
    let uuid_refs: Vec<&[u8]> = uuids.iter().map(String::as_bytes).collect();
    let b_skel = assert_full_parity(
        &uuid_refs,
        None,
        CodecConfig::default(),
        &[uuid_refs[0], uuid_refs[10], b"-4", b"NOT-A-UUID", b"zzzz"],
        &[b"%-4%-8%", b"EXCEPTION%", b"________-____-4___-%"],
    );
    assert_eq!(
        b_skel.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );

    let mut hex_rows: Vec<String> = (0usize..260)
        .map(|i| {
            let len = 24 + (i % 25);
            let mut s = String::with_capacity(len);
            let mut h = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for _ in 0..len {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                s.push(b"0123456789abcdef"[((h >> 60) & 0xF) as usize] as char);
            }
            s
        })
        .collect();
    hex_rows[5] = "non_hex_exception_xyz".to_string();
    let hex_refs: Vec<&[u8]> = hex_rows.iter().map(String::as_bytes).collect();
    let mut hex_val = vec![0xFFu8; 260usize.div_ceil(8)];
    hex_val[2] &= !0b0001_0000;
    hex_val[32] = 0b0000_1111;
    let b_nib = assert_full_parity(
        &hex_refs,
        Some(&hex_val),
        CodecConfig::default(),
        &[
            hex_refs[0],
            hex_refs[5],
            &hex_refs[12][..8],
            b"xyz",
            b"ZZZZ",
        ],
        &[b"%xyz", b"non_hex%", b"%dead%"],
    );
    assert_eq!(b_nib.as_page().residual_mode(), ResidualMode::Nibble16);
}

#[test]
fn parity_radix64_and_raw() {
    let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let b64_rows: Vec<String> = (0u64..260)
        .map(|i| {
            let mut s = String::with_capacity(44);
            let mut h = (i + 17).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            for _ in 0..44 {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                s.push(alpha[((h >> 58) & 63) as usize] as char);
            }
            s
        })
        .collect();
    let b64_refs: Vec<&[u8]> = b64_rows.iter().map(String::as_bytes).collect();
    let b_r64 = assert_full_parity(
        &b64_refs,
        None,
        CodecConfig::default(),
        &[b64_refs[0], b64_refs[130], &b64_refs[7][..10], b"$$$"],
        &[b"%AB%", b"____%"],
    );
    assert_eq!(b_r64.as_page().residual_mode(), ResidualMode::Radix64);

    let raw_storage: Vec<Vec<u8>> = (0u64..130)
        .map(|i| {
            let mut h = (i + 99).wrapping_mul(0xD1B5_4A32_D192_ED03);
            (0..12)
                .map(|_| {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (h >> 56) as u8
                })
                .collect()
        })
        .collect();
    let raw_refs: Vec<&[u8]> = raw_storage.iter().map(Vec::as_slice).collect();
    let _ = assert_full_parity(
        &raw_refs,
        None,
        CodecConfig::default(),
        &[raw_refs[0], raw_refs[65], &raw_refs[10][..4]],
        &[b"%"],
    );
}

#[test]
fn parity_stride8_prefix_and_prefix_dictionary_utf8() {
    let urls: Vec<String> = (0u32..260)
        .map(|i| {
            format!(
                "https://cdn.example.org/assets/v2/region-{:02}/caf\u{00e9}/item-{:05}-hash-{:08x}.webp",
                i / 16,
                i,
                i.wrapping_mul(2_654_435_761)
            )
        })
        .collect();
    let url_refs: Vec<&[u8]> = urls.iter().map(String::as_bytes).collect();
    let b_s8 = assert_full_parity(
        &url_refs,
        None,
        CodecConfig::default(),
        &[
            url_refs[0],
            url_refs[200],
            b"https://cdn.example.org/assets/v2/region-05/",
            "caf\u{00e9}".as_bytes(),
            b".webp",
            b"missing",
        ],
        &[
            b"https://cdn.example.org/%region-05/%webp",
            "%caf\u{00e9}%item-001__-%".as_bytes(),
        ],
    );
    assert!(!b_s8.as_page().is_ascii());

    let prefixes = [
        "https://api.service-alpha.internal/v1/users/",
        "https://api.service-beta.internal/v2/orders/",
        "https://api.service-gamma.internal/v3/events/",
    ];
    let pdict_rows: Vec<String> = (0usize..320)
        .map(|i| {
            let p = prefixes[(i * 7 + 1) % prefixes.len()];
            let mut h = (i as u64 + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut tail = String::with_capacity(20);
            for _ in 0..20 {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                tail.push((33 + ((h >> 56) as u8 % 90)) as char);
            }
            format!("{p}{tail}")
        })
        .collect();
    let pdict_refs: Vec<&[u8]> = pdict_rows.iter().map(String::as_bytes).collect();
    let _ = assert_full_parity(
        &pdict_refs,
        None,
        CodecConfig::default(),
        &[
            pdict_refs[0],
            pdict_refs[150],
            b"https://api.service-beta.internal/v2/",
            b"https://API.SERVICE-BETA.INTERNAL/V2/",
            b"orders/",
        ],
        &[b"https://api.service-%/v2/%", b"%events/%"],
    );
}

#[test]
fn compact_whole_dictionary_url_and_hex_compression_and_full_parity() {
    // Fixed-length templated URL dictionary: `const_prefix + SkeletonNibble16` compresses the
    // embedded `dict_page` >10x with O(1) sorted-unique binary search.
    let url_dict: Vec<String> = (0..512)
        .map(|i| {
            format!(
                "https://news.example.org/2026/04/{:02}/article-{:04}?utm_source=search&ref=home&page={}",
                (i % 28) + 1,
                i,
                i % 7
            )
        })
        .collect();
    let url_rows: Vec<&[u8]> = (0..4096)
        .map(|r| url_dict[(r * 37 + r / 13) % url_dict.len()].as_bytes())
        .collect();

    let url_buf = assert_full_parity(
        &url_rows,
        None,
        CodecConfig::default(),
        &[
            url_dict[0].as_bytes(),
            url_dict[17].as_bytes(),
            url_dict[255].as_bytes(),
            url_dict[511].as_bytes(),
            b"https://news.example.org/missing",
            b"https://news.example.org/2026/04/05/",
            b"&page=3",
            b"article-01",
            b"utm_source=search",
        ],
        &[
            b"https://news.%article-02%",
            b"%ref=home&page=5",
            b"%missing%",
        ],
    );
    let url_page = url_buf.as_page();
    assert_eq!(url_page.anchor_mode(), AnchorMode::WholeDictionary);
    let dict_wire = dict_page_wire(url_buf.as_bytes());
    let dict_page = FrsePage::open_trusted(dict_wire).expect("embedded dict_page");
    assert_ne!(wire_flags(dict_wire) & FLAG_SORTED_UNIQUE, 0);
    assert_ne!(wire_flags(dict_wire) & FLAG_HAS_CONST_PREFIX, 0);
    assert_eq!(dict_page.anchor_mode(), AnchorMode::Direct);
    assert_eq!(dict_page.residual_mode(), ResidualMode::SkeletonNibble16);
    let url_flat_bytes: usize =
        4 + (url_dict.len() + 1) * 4 + url_dict.iter().map(String::len).sum::<usize>();
    let url_wd = url_page.whole_dictionary().expect("wd");
    assert!(url_wd.flat_bytes_range().is_none());
    assert!(url_wd.dictionary_data().is_none());
    let url_anchor_wire = dict_wire.len();
    assert!(
        url_anchor_wire * 10 < url_flat_bytes,
        "expected >10x compression on templated URL dict: dict_page={url_anchor_wire} vs flat_anchors={url_flat_bytes}"
    );
}

#[test]
fn compact_whole_dictionary_variable_url_delta16_compression_and_full_parity() {
    // Variable-length shared-prefix URL dictionary (varying sub-paths/slugs): recursive
    // `Delta16` embedded `dict_page` wins heavily.
    let slugs = [
        "intro",
        "deep-dive",
        "release-notes",
        "benchmarks-v2",
        "faq",
    ];
    let var_url_dict: Vec<String> = (0..512)
        .map(|i| {
            format!(
                "https://news.example.org/2026/04/section-{:02}/topic-{:03}/article-{:04}-{}",
                i / 32,
                (i / 8) % 16,
                i,
                slugs[i % slugs.len()]
            )
        })
        .collect();
    let var_url_rows: Vec<&[u8]> = (0..4096)
        .map(|r| var_url_dict[(r * 37 + r / 13) % var_url_dict.len()].as_bytes())
        .collect();
    let var_buf = assert_full_parity(
        &var_url_rows,
        None,
        CodecConfig::default(),
        &[
            var_url_dict[0].as_bytes(),
            var_url_dict[17].as_bytes(),
            var_url_dict[255].as_bytes(),
            var_url_dict[511].as_bytes(),
            b"https://news.example.org/missing",
            b"https://news.example.org/2026/04/section-03/",
            b"deep-dive",
            b"article-01",
        ],
        &[
            b"https://news.%article-02%",
            b"%release-notes",
            b"%missing%",
        ],
    );
    let var_page = var_buf.as_page();
    assert_eq!(var_page.anchor_mode(), AnchorMode::WholeDictionary);
    let dict_wire = dict_page_wire(var_buf.as_bytes());
    let dict_page = FrsePage::open_trusted(dict_wire).expect("embedded dict_page");
    assert_ne!(wire_flags(dict_wire) & FLAG_SORTED_UNIQUE, 0);
    assert_eq!(
        dict_page.anchor_mode(),
        AnchorMode::Delta16,
        "expected Delta16 embedded dict_page for variable-length URL dict, got {:?}/{:?}",
        dict_page.anchor_mode(),
        dict_page.residual_mode()
    );
    let var_flat_bytes: usize =
        4 + (var_url_dict.len() + 1) * 4 + var_url_dict.iter().map(String::len).sum::<usize>();
    let var_wd = var_page.whole_dictionary().expect("wd");
    assert!(var_wd.flat_bytes_range().is_none());
    assert!(var_wd.dictionary_data().is_none());
    assert!(
        dict_wire.len() * 3 < var_flat_bytes,
        "expected >3x compression on variable-length URL dict: dict_page={} vs flat_anchors={var_flat_bytes}",
        dict_wire.len()
    );
}

#[test]
fn compact_whole_dictionary_hex_compression_and_full_parity() {
    // Blockchain-like hex hash dictionary (random 0x... hex strings: compressed dict_page using
    // Radix or Symbol should save >30% over flat bytes).
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let hex_chars = b"0123456789abcdef";
    let hex_dict: Vec<String> = (0..512)
        .map(|_| {
            let mut s = String::with_capacity(66);
            s.push_str("0x");
            for _ in 0..64 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s.push(hex_chars[((state >> 60) & 0xF) as usize] as char);
            }
            s
        })
        .collect();
    let hex_rows: Vec<&[u8]> = (0..4096)
        .map(|r| hex_dict[(r * 19 + r / 7) % hex_dict.len()].as_bytes())
        .collect();

    let hex_buf = assert_full_parity(
        &hex_rows,
        None,
        CodecConfig::default(),
        &[
            hex_dict[0].as_bytes(),
            hex_dict[31].as_bytes(),
            hex_dict[511].as_bytes(),
            b"0xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            b"0x0",
            b"dead",
            b"abcd",
        ],
        &[b"0x__a%", b"%00%", b"0xzzzz%"],
    );
    let hex_page = hex_buf.as_page();
    assert_eq!(hex_page.anchor_mode(), AnchorMode::WholeDictionary);
    let dict_wire = dict_page_wire(hex_buf.as_bytes());
    let dict_page = FrsePage::open_trusted(dict_wire).expect("embedded dict_page");
    assert_ne!(wire_flags(dict_wire) & FLAG_SORTED_UNIQUE, 0);
    assert_ne!(
        dict_page.residual_mode(),
        ResidualMode::Raw,
        "expected compressed dict_page for hex dict, got {:?}/{:?}",
        dict_page.anchor_mode(),
        dict_page.residual_mode()
    );
    let hex_flat_bytes: usize =
        4 + (hex_dict.len() + 1) * 4 + hex_dict.iter().map(String::len).sum::<usize>();
    let hex_anchor_wire = dict_wire.len();
    eprintln!(
        "[Hex WholeDict] dict=({:?},{:?}), flat_anchors={hex_flat_bytes}B, dict_page={hex_anchor_wire}B ({:.2}x), total_wire={}B",
        dict_page.anchor_mode(),
        dict_page.residual_mode(),
        hex_flat_bytes as f64 / hex_anchor_wire as f64,
        hex_buf.compressed_bytes()
    );
    assert!(
        hex_anchor_wire * 100 < hex_flat_bytes * 70,
        "expected >30% savings on hex dict: dict_page={hex_anchor_wire} vs flat_anchors={hex_flat_bytes}"
    );
}

#[test]
fn compact_whole_dictionary_with_nulls_and_non_ascii_and_delta16_symbol() {
    // Nullable + non-ASCII compact WholeDictionary
    let dict_entries: Vec<String> = (0..128)
        .map(|i| format!("https://café.example.com/résumé/path/{i:04}/données?k={i}"))
        .collect();
    let mut rows: Vec<&[u8]> = Vec::with_capacity(1024);
    let mut validity = vec![0u8; 1024 / 8];
    for i in 0..1024 {
        if i % 11 == 0 {
            rows.push(b"");
        } else {
            rows.push(dict_entries[(i * 7) % dict_entries.len()].as_bytes());
            validity[i / 8] |= 1u8 << (i % 8);
        }
    }
    let buf = assert_full_parity(
        &rows,
        Some(&validity),
        CodecConfig::default(),
        &[
            dict_entries[0].as_bytes(),
            dict_entries[63].as_bytes(),
            b"",
            b"https://caf\xc3\xa9.example.com/",
            b"donn\xc3\xa9es",
        ],
        &[b"%r\xc3\xa9sum\xc3\xa9%"],
    );
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);
    assert!(!page.is_ascii());
    assert!(page.has_nulls());

    // Delta16 with Symbol residuals on clustered/sorted variable-length URL paths.
    let envs = ["prod", "staging", "analytics", "ml-pipeline"];
    let slugs = ["events", "clicks", "metrics", "audit-trail", "sessions"];
    let d16_storage: Vec<String> = (0..2400)
        .map(|i| {
            format!(
                "https://storage.googleapis.com/org-{:03}-{}/bucket-{:03}/partition-{:02}/part-{:05}-{}.parquet",
                i / 8,
                envs[(i / 8) % envs.len()],
                (i / 8) % 97,
                (i / 8) % 16,
                i,
                slugs[i % slugs.len()]
            )
        })
        .collect();
    let d16_rows: Vec<&[u8]> = d16_storage.iter().map(String::as_bytes).collect();
    let d16_buf = assert_full_parity(
        &d16_rows,
        None,
        CodecConfig::default().with_whole_dictionary(false),
        &[
            d16_storage[0].as_bytes(),
            d16_storage[1200].as_bytes(),
            d16_storage[2399].as_bytes(),
            b"https://storage.googleapis.com/missing",
            b"partition-05",
            b".parquet",
        ],
        &[b"https://%org-020%parquet", b"%missing%"],
    );
    let d16_page = d16_buf.as_page();
    assert_eq!(d16_page.anchor_mode(), AnchorMode::Delta16);
}

fn make_german_view(bytes: &[u8], buffer_index: u32, offset: u32) -> u128 {
    let len = u32::try_from(bytes.len()).expect("len fits u32");
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&len.to_le_bytes());
    if bytes.len() <= 12 {
        raw[4..4 + bytes.len()].copy_from_slice(bytes);
    } else {
        raw[4..8].copy_from_slice(&bytes[0..4]);
        raw[8..12].copy_from_slice(&buffer_index.to_le_bytes());
        raw[12..16].copy_from_slice(&offset.to_le_bytes());
    }
    u128::from_le_bytes(raw)
}

fn read_german_view(view: u128, expected_buffer_id: u32, data: &[u8]) -> Vec<u8> {
    let raw = view.to_le_bytes();
    let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if len <= 12 {
        // Inline padding bytes must be zero.
        for &pad in &raw[4 + len..16] {
            assert_eq!(pad, 0, "inline German-string view must be zero-padded");
        }
        raw[4..4 + len].to_vec()
    } else {
        let prefix = &raw[4..8];
        let buf_idx = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let offset = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        assert_eq!(buf_idx, expected_buffer_id, "buffer_id mismatch");
        let slice = &data[offset..offset + len];
        assert_eq!(&slice[0..4], prefix, "4-byte prefix mismatch");
        slice.to_vec()
    }
}

fn assert_whole_dict_decode_groups(
    wd: WholeDictView<'_>,
    full_dict_data: &[u8],
    full_dict_offsets: &[u32],
) {
    let gsize = wd.group_size();
    assert!(gsize == 1 || gsize == 16);
    let n_groups = wd.dictionary_count().div_ceil(gsize);
    let mut g_data = Vec::new();
    let mut g_offsets = Vec::new();
    for g in 0..n_groups {
        wd.decode_group(g, &mut g_data, &mut g_offsets)
            .expect("decode_group");
        let start_id = g * gsize;
        let end_id = (start_id + gsize).min(wd.dictionary_count());
        assert_eq!(g_offsets.len(), (end_id - start_id) as usize + 1);
        for (lane, id) in (start_id..end_id).enumerate() {
            let gs = g_offsets[lane] as usize;
            let ge = g_offsets[lane + 1] as usize;
            let fs = full_dict_offsets[id as usize] as usize;
            let fe = full_dict_offsets[id as usize + 1] as usize;
            assert_eq!(&g_data[gs..ge], &full_dict_data[fs..fe]);
        }
    }
    assert!(matches!(
        wd.decode_group(n_groups, &mut g_data, &mut g_offsets),
        Err(FrseError::IdOutOfBounds { .. })
    ));
}

fn build_german_views_dict_entries() -> Vec<String> {
    let mut dict_entries: Vec<String> = vec![
        String::new(),
        "a".to_string(),
        "exact_12byte".to_string(),
        "thirteen_byte".to_string(),
    ];
    for i in 0..48 {
        if i % 3 == 0 {
            dict_entries.push(format!("short_{i:02}"));
        } else {
            dict_entries.push(format!(
                "https://cdn.example.com/assets/v2/item-{i:04}/payload.bin"
            ));
        }
    }
    dict_entries
}

#[test]
fn german_string_views_gather_and_decode_group() {
    // WholeDictionary with mixed <= 12B inline, > 12B out-of-line, empty, and NULL rows.
    let dict_entries = build_german_views_dict_entries();

    let n_rows = 400usize;
    let mut rows: Vec<&[u8]> = Vec::with_capacity(n_rows);
    let mut validity = vec![0u8; n_rows.div_ceil(8)];
    for i in 0..n_rows {
        if i % 13 == 0 {
            rows.push(b"");
        } else {
            rows.push(dict_entries[(i * 7) % dict_entries.len()].as_bytes());
            validity[i / 8] |= 1u8 << (i % 8);
        }
    }

    let wd_buf = FrseCodec::default()
        .encode_with(EncodeInput::slices(&rows).with_validity(&validity))
        .expect("encode whole dict");
    let wd_page = wd_buf.as_page();
    assert_eq!(wd_page.anchor_mode(), AnchorMode::WholeDictionary);
    let wd = wd_page.whole_dictionary().expect("whole_dictionary view");

    let mut full_dict_data = Vec::new();
    let mut full_dict_offsets = Vec::new();
    wd.materialize_dict(&mut full_dict_data, &mut full_dict_offsets);
    assert_whole_dict_decode_groups(wd, &full_dict_data, &full_dict_offsets);

    // Build dict_views with buffer_index = 0 and test gather_views_range with buffer_id = 0 and 5.
    let dict_views: Vec<u128> = (0..wd.dictionary_count() as usize)
        .map(|id| {
            let s = full_dict_offsets[id] as usize;
            let e = full_dict_offsets[id + 1] as usize;
            make_german_view(
                &full_dict_data[s..e],
                0,
                u32::try_from(s).expect("dict offset fits u32"),
            )
        })
        .collect();

    for buf_id in [0u32, 5u32] {
        let mut views = Vec::new();
        wd.gather_views_range(17..189, &dict_views, buf_id, &mut views)
            .expect("gather_views_range first");
        wd.gather_views_range(189..320, &dict_views, buf_id, &mut views)
            .expect("gather_views_range second");
        assert_eq!(views.len(), 320 - 17);
        for (i, &v) in views.iter().enumerate() {
            let row_idx = 17 + i;
            let got = read_german_view(v, buf_id, &full_dict_data);
            if row_idx % 13 == 0 {
                assert_eq!(v, 0u128);
            } else {
                assert_eq!(got.as_slice(), rows[row_idx]);
            }
        }
    }
    assert!(matches!(
        wd.gather_views_range(0..10, &dict_views[..1], 0, &mut Vec::new()),
        Err(FrseError::BufferTooSmall { .. })
    ));
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "intentional inverted range bounds-check test"
    )]
    let inverted = 10..5;
    assert!(matches!(
        wd.gather_views_range(inverted, &dict_views, 0, &mut Vec::new()),
        Err(FrseError::RangeOutOfBounds { .. })
    ));
}

fn bitmap_to_vec(bitmap: &[u64], row_count: usize) -> Vec<bool> {
    (0..row_count)
        .map(|i| (bitmap[i / 64] >> (i % 64)) & 1 != 0)
        .collect()
}

fn assert_contains_parity(
    page: FrsePage<'_>,
    ref_rows: &RefRows<'_>,
    needle: &[u8],
    ignore_case: bool,
    mask_opt: Option<&[u64]>,
    out: &mut Vec<u64>,
) {
    let mut f = page.filter();
    if ignore_case {
        f = f.ignore_ascii_case();
    }
    if let Some(m) = mask_opt {
        f = f.with_selection_mask(m);
    }
    f.contains(needle, out).expect("contains");
    let got = bitmap_to_vec(out, ref_rows.rows.len());
    for i in 0..ref_rows.rows.len() {
        let selected = mask_opt.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
        let expected = selected
            && ref_rows.opt(i).is_some_and(|r| {
                r.windows(needle.len()).any(|w| {
                    if ignore_case {
                        w.eq_ignore_ascii_case(needle)
                    } else {
                        w == needle
                    }
                })
            });
        assert_eq!(
            got[i],
            expected,
            "contains mismatch row={i} needle={:?} ci={ignore_case} masked={}",
            String::from_utf8_lossy(needle),
            mask_opt.is_some()
        );
    }
}

fn build_prefix_dict_nfa_fixture() -> (Vec<String>, Vec<u8>) {
    let prefixes = [
        "https://news.example.com/articles/abX/",
        "https://shop.example.org/catalog/",
        "https://docs.example.net/reference/",
        "http://alpha.beta.io/ab",
        "https://blog.example.com/posts/",
        "https://media.example.org/videos/",
        "https://analytics-us-east-1.cloud.internal/v4/telemetry/events/ingest/cluster-alpha-09/shard-north-east/batch-stream/",
        "https://warehouse-eu-west-2.storage.internal/v3/lakehouse/partitions/delta-table-42/snapshot-west-eu/compaction-run/",
        "https://billing-ap-south-1.finance.internal/v2/invoices/reconciliation/ledger-entry-88/settlement-south/quarterly-tax/",
        "https://identity-us-west-2.security.internal/v5/oauth2/sessions/audit/principal-key-71/revocation-west/token-refresh/",
        "https://search-eu-central-1.discovery.internal/v1/shards/documents/inverted-index-53/ranking-central/query-rewrite/",
        "https://messaging-ap-northeast-1.realtime.internal/v6/channels/dispatch/fanout-broker-17/delivery-tokyo/ack-pipeline/",
    ];
    let mut storage: Vec<String> = Vec::with_capacity(512);
    let mut validity = vec![0u8; 512 / 8];
    for i in 0..512 {
        if i % 37 == 0 {
            storage.push(String::new());
            continue;
        }
        validity[i / 8] |= 1u8 << (i % 8);
        if i % 29 == 0 {
            storage.push(String::new());
            continue;
        }
        let pfx = prefixes[i % prefixes.len()];
        let suffix = match i % 11 {
            0 => format!("google-search-query-{i:04}/index.html?lang=en&page=1"),
            1 => format!("cdef-boundary-hit-{i:04}/details.html?ref=home"),
            2 => format!("item-special-crossing-{i:04}/view.html?utm=test"),
            _ => format!(
                "story-topic-archive-{i:04}/content.html?sort=desc&v={}",
                i % 19
            ),
        };
        storage.push(format!("{pfx}{suffix}"));
    }
    (storage, validity)
}

#[test]
fn framed_symbol_contains_and_like_with_nulls() {
    let (storage, validity) = build_prefix_dict_nfa_fixture();
    let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
    let buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode_with(EncodeInput::slices(&rows).with_validity(&validity))
        .expect("encode Framed + Symbol");
    let page = buf.as_page();
    assert!(matches!(
        page.anchor_mode(),
        AnchorMode::Direct | AnchorMode::Delta16
    ));
    assert_eq!(page.residual_mode(), ResidualMode::Symbol);

    let ref_rows = RefRows {
        rows: &rows,
        validity: Some(&validity),
    };
    let needles: &[&[u8]] = &[
        b"google-search",
        b"never-present-token",
        b"ZZZ\x7fQQQ",
        b"google-search-query-0011/index.html",
        b"shop.example.org",
        b"https://news.example.com/articles/",
        b"/catalog/item-sp",
        b"abX/cdef-boundary",
        b"io/abcdef-boundary",
        b"https://shop.example.org/catalog/item-special-crossing-",
        b"abc",
        b"CATALOG/ITEM-SP",
    ];
    let sel_mask: Vec<u64> = (0..512 / 64)
        .map(|w| {
            if w % 2 == 0 {
                0x0001_0010_0100_0005
            } else {
                0xAAAA_AAAA_AAAA_AAAA
            }
        })
        .collect();

    let mut out = Vec::new();
    for &needle in needles {
        for ignore_case in [false, true] {
            for mask_opt in [None, Some(sel_mask.as_slice())] {
                assert_contains_parity(page, &ref_rows, needle, ignore_case, mask_opt, &mut out);
            }
        }
    }
}

#[test]
fn delta16_symbol_prefix_boundary_contains() {
    // Delta16 boundary crossing edge case: prev has "abX", next shares "ab" + "c" = "abc".
    let d16_storage: Vec<String> = (0..2400)
        .map(|i| {
            let group = i / 8;
            match i % 8 {
                3 => format!(
                    "https://host-{group:03}.example.com/path-{group:03}/ab/c-item-{i:04}.html"
                ),
                4 => format!(
                    "https://host-{group:03}.example.com/path-{group:03}/abc-crossing-{i:04}.html"
                ),
                _ => format!(
                    "https://host-{group:03}.example.com/path-{group:03}/abX-anchor-{i:04}.html"
                ),
            }
        })
        .collect();
    let d16_rows: Vec<&[u8]> = d16_storage.iter().map(String::as_bytes).collect();
    let d16_buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode_with(EncodeInput::slices(&d16_rows))
        .expect("encode Delta16 + Symbol");
    let d16_page = d16_buf.as_page();
    assert_eq!(d16_page.anchor_mode(), AnchorMode::Delta16);
    assert_eq!(d16_page.residual_mode(), ResidualMode::Symbol);

    let ref_rows = RefRows {
        rows: &d16_rows,
        validity: None,
    };
    let mut out = Vec::new();
    assert_contains_parity(d16_page, &ref_rows, b"abc", false, None, &mut out);
    assert_contains_parity(d16_page, &ref_rows, b"ABC", true, None, &mut out);
}

fn assert_empty_eq_ne_parity(
    page: FrsePage<'_>,
    ref_rows: &RefRows<'_>,
    sel_mask: &[u64],
    eq_out: &mut Vec<u64>,
    ne_out: &mut Vec<u64>,
) {
    for ignore_case in [false, true] {
        for mask_opt in [None, Some(sel_mask)] {
            let mut f = page.filter();
            if ignore_case {
                f = f.ignore_ascii_case();
            }
            if let Some(m) = mask_opt {
                f = f.with_selection_mask(m);
            }
            f.eq(b"", eq_out).expect("eq empty");
            f.ne(b"", ne_out).expect("ne empty");
            let (got_eq, got_ne) = (
                bitmap_to_vec(eq_out, ref_rows.rows.len()),
                bitmap_to_vec(ne_out, ref_rows.rows.len()),
            );
            for i in 0..ref_rows.rows.len() {
                let selected = mask_opt.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
                assert_eq!(
                    got_eq[i],
                    selected && ref_rows.opt(i) == Some(b"".as_slice())
                );
                assert_eq!(
                    got_ne[i],
                    selected && ref_rows.opt(i).is_some_and(|r| !r.is_empty())
                );
            }
        }
    }
}

#[test]
fn framed_empty_string_eq_and_ne_fast_path() {
    let words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    ];
    let mut url_storage = Vec::with_capacity(260);
    let mut direct_storage = Vec::with_capacity(260);
    let mut validity = vec![0u8; 260usize.div_ceil(8)];
    for i in 0..260 {
        if i % 17 == 0 {
            url_storage.push(String::new());
            direct_storage.push(String::new());
            continue;
        }
        validity[i / 8] |= 1u8 << (i % 8);
        if i % 5 == 0 {
            url_storage.push(String::new());
            direct_storage.push(String::new());
        } else if i % 7 == 0 {
            url_storage.push(format!("x{i}"));
            direct_storage.push(format!("y{i}"));
        } else {
            url_storage.push(format!(
                "https://cdn{}.example.com/static/assets/bundle-{i:04}.js",
                i % 3
            ));
            direct_storage.push(format!(
                "{}-{}-{} message payload number {i:04} with varied text",
                words[i % words.len()],
                words[(i * 3) % words.len()],
                words[(i * 7) % words.len()],
            ));
        }
    }
    let sel_mask: Vec<u64> = (0..260usize.div_ceil(64))
        .map(|i| {
            if i % 2 == 0 {
                0x5555_5555_5555_5555
            } else {
                0xF0F0_F0F0_F0F0_F0F0
            }
        })
        .collect();
    let (mut eq_out, mut ne_out) = (Vec::new(), Vec::new());
    for storage in [&url_storage, &direct_storage] {
        let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
        let ref_rows = RefRows {
            rows: &rows,
            validity: Some(&validity),
        };
        let buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode_with(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("encode framed page");
        let page = buf.as_page();
        assert_ne!(page.anchor_mode(), AnchorMode::WholeDictionary);
        assert_empty_eq_ne_parity(page, &ref_rows, &sel_mask, &mut eq_out, &mut ne_out);
    }
}

fn assert_symbol_indices_and_mask_range_parity(page: FrsePage<'_>, ref_rows: &RefRows<'_>) {
    let (mut out, mut offs) = (Vec::new(), Vec::new());
    let sparse: Vec<u32> = (0..320u32).step_by(17).collect();
    let dense: Vec<u32> = (0..320u32).filter(|i| i % 10 != 0).collect();
    let mixed = [319u32, 0, 13, 19, 13, 250, 7, 7, 19, 128];
    let zero_bytes = [0u32, 13, 19, 26, 38];
    for ids in [sparse.as_slice(), dense.as_slice(), &mixed, &zero_bytes] {
        page.decode()
            .indices(ids, &mut out, &mut offs)
            .expect("indices");
        assert_eq!((out.clone(), offs.clone()), ref_rows.decode_indices(ids));
    }

    let range = 33..291u32;
    let rlen = (range.end - range.start) as usize;
    let mut sparse_mask = vec![0u64; rlen.div_ceil(64)];
    for i in (0..rlen).step_by(11) {
        sparse_mask[i / 64] |= 1u64 << (i % 64);
    }
    page.decode()
        .mask_range(range.clone(), &sparse_mask, &mut out, &mut offs)
        .expect("sparse mask_range");
    let exp_sparse: Vec<u32> = (0..rlen)
        .filter(|&i| (sparse_mask[i / 64] >> (i % 64)) & 1 != 0)
        .map(|i| range.start + u32::try_from(i).expect("fits u32"))
        .collect();
    assert_eq!(
        (out.clone(), offs.clone()),
        ref_rows.decode_indices(&exp_sparse)
    );

    let mut dense_mask = vec![u64::MAX; rlen.div_ceil(64)];
    dense_mask[0] &= !1u64;
    page.decode()
        .mask_range(range.clone(), &dense_mask, &mut out, &mut offs)
        .expect("dense mask_range");
    let exp_dense: Vec<u32> = (1..rlen)
        .map(|i| range.start + u32::try_from(i).expect("fits u32"))
        .collect();
    assert_eq!((out, offs), ref_rows.decode_indices(&exp_dense));
}

#[test]
fn decode_indices_symbol_sparse_dense_and_nulls() {
    let words = [
        "north", "south", "east", "west", "central", "metro", "coastal", "alpine", "valley",
    ];
    let mut url_storage = Vec::with_capacity(320);
    let mut direct_storage = Vec::with_capacity(320);
    let mut validity = vec![0u8; 320 / 8];
    for i in 0..320 {
        if i % 19 == 0 {
            url_storage.push(String::new());
            direct_storage.push(String::new());
            continue;
        }
        validity[i / 8] |= 1u8 << (i % 8);
        if i % 13 == 0 {
            url_storage.push(String::new());
            direct_storage.push(String::new());
        } else {
            url_storage.push(format!(
                "https://api{}.service.internal/v2/records/row-{i:04}/payload?ok=true",
                i % 4
            ));
            direct_storage.push(format!(
                "{}:{}:{} record body with tokens row-{i:04} and status=active",
                words[i % words.len()],
                words[(i * 5) % words.len()],
                words[(i * 2) % words.len()],
            ));
        }
    }
    for storage in [&url_storage, &direct_storage] {
        let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
        let ref_rows = RefRows {
            rows: &rows,
            validity: Some(&validity),
        };
        let buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode_with(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("encode symbol page");
        let page = buf.as_page();
        assert_eq!(page.residual_mode(), ResidualMode::Symbol);
        assert_symbol_indices_and_mask_range_parity(page, &ref_rows);
    }
}

fn build_mixed_dirty_prefix_dict_rows() -> Vec<String> {
    let p0 = "https://alpha.example.com/static/assets/dir/";
    let p1 = "https://beta.example.com/static/assets/dir/";
    let p2 = "https://gamma.example.com/static/assets/log";
    let p3 = "https://google.example.com/static/assets/dir/";
    let words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "hotel", "india", "juliet",
        "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
        "uniform", "victor", "whiskey", "xray", "yankee", "zulu",
    ];
    (0..384usize)
        .map(|i| {
            let (g, lane) = (i / 64, i % 64);
            let clean = if lane % 2 == 0 { p0 } else { p1 };
            let (w1, w2) = (words[i % words.len()], words[(i * 7 + 3) % words.len()]);
            match (g, lane) {
                (1, 3) => format!("{p3}{w1}/row-{i}/prefix-only-hit-{w2}.html"),
                (1, 11) => format!("{p2}oogle/{w1}/row-{i}/crossing-hit.html"),
                (1, 19) => format!("{p2}/{w1}/row-{i}/dirty-tail-no-match.html"),
                (2, 2) => format!("{p3}{w1}/row-{i}/early-prefix-hit.html"),
                (2, 5) => format!("{p2}oogle/{w1}/row-{i}/early-crossing-hit.html"),
                (2, 7) => format!("{p2}OOGLE/{w1}/row-{i}/early-ci-crossing-hit.html"),
                (2, 50) => format!("{p0}{w1}/row-{i}/late-google-residual-hit-{w2}.html"),
                (2, 55) => format!("{p1}{w1}/row-{i}/late-GoOgLe-ci-residual-hit-{w2}.html"),
                (3, 4) => format!("{p2}oogle-long-needle-verify-12345/{w1}/row-{i}.html"),
                (3, 48) => format!("{p0}{w1}/row-{i}/google-long-needle-verify-12345-{w2}.html"),
                (4 | 5, 1) => format!("{p2}OoGlE/{w1}/row-{i}/mixed-case-cross.html"),
                (4 | 5, 33) => format!("{p3}{w1}/row-{i}/prefix-hit-late-group-{w2}.html"),
                (4 | 5, 60) => format!("{p1}{w1}/row-{i}/tail-google-hit-{w2}.html"),
                _ => format!("{clean}{w1}/{i}/{w2}-clean-{lane}.html"),
            }
        })
        .collect()
}

#[test]
fn framed_symbol_nfa_per_group_prescan_mixed_needles() {
    let storage = build_mixed_dirty_prefix_dict_rows();
    let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
    let buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&rows)
        .expect("encode Framed+Symbol page");
    let page = buf.as_page();
    assert!(matches!(
        page.anchor_mode(),
        AnchorMode::Direct | AnchorMode::Delta16
    ));
    assert_eq!(page.residual_mode(), ResidualMode::Symbol);

    let sel_mask: Vec<u64> = (0..rows.len().div_ceil(64))
        .map(|g| {
            if g % 2 == 0 {
                u64::MAX
            } else {
                0xAAAA_AAAA_AAAA_AAAA
            }
        })
        .collect();
    let needles: &[&[u8]] = &[
        b"google",
        b"GOOGLE",
        b"GoOgLe",
        b"google-long-needle-verify-12345",
        b"never-present-token",
    ];
    let mut out = Vec::new();
    for &needle in needles {
        for ignore_case in [false, true] {
            for mask_opt in [None, Some(sel_mask.as_slice())] {
                let mut f = page.filter();
                if ignore_case {
                    f = f.ignore_ascii_case();
                }
                if let Some(m) = mask_opt {
                    f = f.with_selection_mask(m);
                }
                f.contains(needle, &mut out).expect("contains");
                let got = bitmap_to_vec(&out, rows.len());
                for (i, &row) in rows.iter().enumerate() {
                    let selected = mask_opt.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
                    let expected = selected
                        && row.windows(needle.len()).any(|w| {
                            if ignore_case {
                                w.eq_ignore_ascii_case(needle)
                            } else {
                                w == needle
                            }
                        });
                    assert_eq!(got[i], expected, "row {i} ignore_case={ignore_case}");
                }
            }
        }
    }
}

#[test]
fn delta16_nibble16_eq_filter_parity() {
    // Sorted strings where each group shares a long prefix (using the same <=16-byte alphabet so
    // in-stream Delta16 group leaders also fit Nibble16) + digit suffix naturally select
    // Delta16 + Nibble16. Include a few exception rows containing 'Z' to also exercise exception
    // equality.
    let mut storage = Vec::with_capacity(512);
    for i in 0..512usize {
        let bucket = i / 8;
        let mix = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x1234_5678_9ABC_DEF0);
        let digits = format!("{mix:020}{:04}", (mix >> 17) % 10_000);
        let len = 20 + (i % 5);
        if i == 17 || i == 240 {
            storage.push(format!(
                "aaaa-{bucket:03}-bbbb-{bucket:04}-cccc-Z{}",
                &digits[..len - 1]
            ));
        } else {
            storage.push(format!(
                "aaaa-{bucket:03}-bbbb-{bucket:04}-cccc-{}",
                &digits[..len]
            ));
        }
    }
    storage.sort();
    let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
    let buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&rows)
        .expect("encode Delta16+Nibble16 page");
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Delta16);
    assert_eq!(page.residual_mode(), ResidualMode::Nibble16);

    let sel_mask: Vec<u64> = vec![0x5555_5555_5555_5555; rows.len().div_ceil(64)];
    let needles: Vec<&[u8]> = vec![
        rows[0],
        rows[42],
        rows[511],
        storage
            .iter()
            .find(|s| s.contains('Z'))
            .expect("exception row")
            .as_bytes(),
        b"aaaa-005-bbbb-0005-cccc-ffffffffffffffff",
        b"dddd-005-bbbb-0005-cccc-000000000000002a",
        b"short",
        b"",
    ];
    let mut out = Vec::new();
    for needle in needles {
        for mask_opt in [None, Some(sel_mask.as_slice())] {
            let mut f = page.filter();
            if let Some(m) = mask_opt {
                f = f.with_selection_mask(m);
            }
            f.eq(needle, &mut out).expect("eq");
            let got = bitmap_to_vec(&out, rows.len());
            for (i, &row) in rows.iter().enumerate() {
                let selected = mask_opt.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
                assert_eq!(got[i], selected && row == needle, "mismatch at row {i}");
            }
        }
    }
}

fn assert_chunked_decode_parity(page: FrsePage<'_>, ref_rows: &RefRows<'_>, n: usize) {
    let (mut out, mut offs) = (Vec::new(), Vec::new());
    page.decode().all(&mut out, &mut offs);
    assert_eq!((out.clone(), offs.clone()), ref_rows.decode_all());

    let mut slice_out = vec![0u8; page.total_raw_bytes() as usize];
    let mut slice_offs = vec![0u32; n + 1];
    assert_eq!(
        page.decode()
            .all_into(&mut slice_out, &mut slice_offs)
            .expect("all_into"),
        page.total_raw_bytes(),
    );
    assert_eq!((slice_out, slice_offs), ref_rows.decode_all());

    for r in [0..0u32, 100..100, 5..12, 250..260, 64..320, 37..543, 0..600] {
        page.decode()
            .range(r.clone(), &mut out, &mut offs)
            .expect("range");
        assert_eq!((out.clone(), offs.clone()), ref_rows.decode_range(r));
    }
}

#[test]
fn prefix_dict_and_stride8_symbol_chunked_decode_parity() {
    let n = 600usize;
    let mut validity = vec![0u8; n.div_ceil(8)];
    let (mut pfx_dict_storage, mut stride8_storage) =
        (Vec::with_capacity(n), Vec::with_capacity(n));
    let hosts = [
        "https://cdn0.example.org/assets/v2/",
        "https://cdn1.example.org/assets/v2/",
        "https://api.service.internal/records/",
        "https://media.static.net/images/2026/",
    ];
    for i in 0..n {
        if i % 29 == 0 {
            pfx_dict_storage.push(String::new());
            stride8_storage.push(String::new());
            continue;
        }
        validity[i / 8] |= 1u8 << (i % 8);
        let (p_row, s_row) = if i % 31 == 0 {
            (String::new(), String::new())
        } else if i % 23 == 0 {
            (
                hosts[i % hosts.len()].to_string(),
                format!("org/project/module-{:02}/", i / 100),
            )
        } else {
            (
                format!(
                    "{}bundle-{i:04}-chunk-payload-segment-{}.js?v={}",
                    hosts[i % hosts.len()],
                    i % 17,
                    i % 7
                ),
                format!(
                    "org/project/module-{:02}/component-{:03}/handler_row_{i}_payload_{}",
                    i / 100,
                    (i / 8) % 25,
                    ["ok", "warn", "retry", "timeout"][i % 4]
                ),
            )
        };
        pfx_dict_storage.push(p_row);
        stride8_storage.push(s_row);
    }

    for (storage, expect_delta16) in [
        (pfx_dict_storage.as_slice(), false),
        (stride8_storage.as_slice(), true),
    ] {
        let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
        let ref_rows = RefRows {
            rows: &rows,
            validity: Some(&validity),
        };
        let buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode_with(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("encode symbol page");
        let page = buf.as_page();
        if expect_delta16 {
            assert_eq!(page.anchor_mode(), AnchorMode::Delta16);
        } else {
            assert!(matches!(
                page.anchor_mode(),
                AnchorMode::Direct | AnchorMode::Delta16
            ));
        }
        assert_eq!(page.residual_mode(), ResidualMode::Symbol);
        assert_chunked_decode_parity(page, &ref_rows, n);
    }
}

fn build_delta16_sparse_groups_fixture() -> (Vec<String>, Vec<u8>) {
    // 128 rows (8 groups of 16):
    // - Group 0 (0..16): leading NULLs + empty strings before first non-empty row, then deep LCP chain.
    // - Group 1 (16..32): all NULLs.
    // - Group 2 (32..48): all empty strings (valid, 0 B).
    // - Group 3 (48..64): alternating NULL, empty, and stepped prefix lengths (plen grows then shrinks).
    // - Groups 4..8 (64..128): full sorted chains exercising 4-quarter SIMD batch decode.
    let n = 128usize;
    let mut storage = Vec::with_capacity(n);
    let mut validity = vec![0u8; n.div_ceil(8)];
    for i in 0..n {
        let g = i / 16;
        let lane = i % 16;
        match g {
            0 => match lane {
                0..=2 => storage.push(String::new()),
                3..=4 => {
                    validity[i / 8] |= 1u8 << (i % 8);
                    storage.push(String::new());
                }
                _ => {
                    validity[i / 8] |= 1u8 << (i % 8);
                    let depth = if lane < 11 { lane - 4 } else { 16 - lane };
                    let pfx: String = (0..depth).map(|d| format!("seg{d:02}/")).collect();
                    storage.push(format!(
                        "https://deep.example.org/root/{pfx}leaf-{lane:02}.dat"
                    ));
                }
            },
            1 => storage.push(String::new()),
            2 => {
                validity[i / 8] |= 1u8 << (i % 8);
                storage.push(String::new());
            }
            3 => {
                if lane % 3 == 0 {
                    storage.push(String::new());
                } else {
                    validity[i / 8] |= 1u8 << (i % 8);
                    if lane % 3 == 1 {
                        storage.push(String::new());
                    } else {
                        storage.push(format!(
                            "https://mixed.example.org/group3/sub-{}/item-{lane:02}.json",
                            lane / 4
                        ));
                    }
                }
            }
            _ => {
                validity[i / 8] |= 1u8 << (i % 8);
                storage.push(format!(
                    "https://batch-{g:02}.example.org/2026/04/path/common/prefix/row-{lane:02}-payload.parquet"
                ));
            }
        }
    }
    (storage, validity)
}

#[test]
fn delta16_backward_skip_ra_unaligned_ranges_and_sparse_groups() {
    let (storage, validity) = build_delta16_sparse_groups_fixture();
    let n_u32 = u32::try_from(storage.len()).expect("fixture len fits u32");
    let rows: Vec<&[u8]> = storage.iter().map(String::as_bytes).collect();
    let buf = assert_full_parity(
        &rows,
        Some(&validity),
        CodecConfig::default().with_whole_dictionary(false),
        &[
            rows[5],
            rows[10],
            rows[15],
            rows[35],
            rows[50],
            rows[64],
            rows[79],
            rows[127],
            b"",
            b"https://deep.example.org/root/",
            b"leaf-09.dat",
            b"missing-sentinel",
        ],
        &[b"https://%leaf-__%", b"%payload.parquet", b"%nope%"],
    );
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Delta16);

    let ref_rows = RefRows {
        rows: &rows,
        validity: Some(&validity),
    };
    let mut row_buf = Vec::new();
    let mut range_data = Vec::new();
    let mut range_offs = Vec::new();
    for r in 0..n_u32 {
        let valid = page.decode().row(r, &mut row_buf).expect("row");
        assert_eq!(valid, ref_rows.opt(r as usize).is_some());
        if let Some(exp) = ref_rows.opt(r as usize) {
            assert_eq!(row_buf.as_slice(), exp, "RA mismatch at row {r}");
            assert!(
                page.rows().eq(r, exp).expect("eq"),
                "rows().eq self failed at {r}"
            );
            assert!(!page.rows().eq(r, b"wrong").expect("eq wrong"));
        }
    }
    for start in 0..40u32 {
        for end in [
            start,
            (start + 1).min(n_u32),
            (start + 17).min(n_u32),
            n_u32,
        ] {
            page.decode()
                .range(start..end, &mut range_data, &mut range_offs)
                .expect("unaligned range");
            assert_eq!(
                (range_data.clone(), range_offs.clone()),
                ref_rows.decode_range(start..end),
                "unaligned range {start}..{end} mismatch"
            );
        }
    }
}

fn escape_like_literal(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + 2);
    for &b in bytes {
        if matches!(b, b'%' | b'_' | b'\\') {
            out.push(b'\\');
        }
        out.push(b);
    }
    out
}

fn assert_pruner_range_zero_false_negatives(
    page: FrsePage<'_>,
    expected: &RefRows<'_>,
    needles: &[&[u8]],
    hits: &mut Vec<u64>,
) {
    let pruner = page.prune();
    for &needle in needles {
        for (lower, upper) in [
            (Bound::Unbounded, Bound::Excluded(needle)),
            (Bound::Unbounded, Bound::Included(needle)),
            (Bound::Excluded(needle), Bound::Unbounded),
            (Bound::Included(needle), Bound::Unbounded),
        ] {
            page.filter().between(lower, upper, hits).expect("between");
            if hits.iter().any(|&w| w != 0) {
                assert!(
                    pruner.might_contain_range(lower, upper),
                    "FN might_contain_range({lower:?}, {upper:?})"
                );
            }
        }
    }
    if needles.len() >= 2 {
        let lo = needles[0].min(needles[1]);
        let hi = needles[0].max(needles[1]);
        if (0..expected.rows.len()).any(|i| expected.opt(i).is_some_and(|r| r >= lo && r <= hi)) {
            assert!(
                pruner.might_contain_range(Bound::Included(lo), Bound::Included(hi)),
                "FN might_contain_range({lo:?}..={hi:?})"
            );
        }
    }
}

fn assert_pruner_zero_false_negatives(
    page: FrsePage<'_>,
    expected: &RefRows<'_>,
    needles: &[&[u8]],
    like_patterns: &[&[u8]],
) {
    let pruner = page.prune();
    let mut hits = Vec::new();
    for &needle in needles {
        page.filter().eq(needle, &mut hits).expect("eq");
        if hits.iter().any(|&w| w != 0) {
            assert!(pruner.might_contain(needle), "FN might_contain({needle:?})");
        }
        page.filter().starts_with(needle, &mut hits).expect("sw");
        if hits.iter().any(|&w| w != 0) {
            assert!(
                pruner.might_contain_prefix(needle),
                "FN might_contain_prefix({needle:?})"
            );
        }
        page.filter().ends_with(needle, &mut hits).expect("ew");
        if hits.iter().any(|&w| w != 0) {
            let mut pat = vec![b'%'];
            pat.extend_from_slice(&escape_like_literal(needle));
            assert!(
                pruner.might_contain_like(&pat),
                "FN might_contain_like suffix({needle:?})"
            );
        }
        page.filter().contains(needle, &mut hits).expect("contains");
        if hits.iter().any(|&w| w != 0) {
            let mut pat = vec![b'%'];
            pat.extend_from_slice(&escape_like_literal(needle));
            pat.push(b'%');
            assert!(
                pruner.might_contain_like(&pat),
                "FN might_contain_like substr({needle:?})"
            );
        }
    }
    assert_pruner_range_zero_false_negatives(page, expected, needles, &mut hits);
    for &pat in like_patterns {
        page.filter().like(pat, &mut hits).expect("like");
        if hits.iter().any(|&w| w != 0) {
            assert!(
                pruner.might_contain_like(pat),
                "FN might_contain_like({pat:?})"
            );
        }
    }
}

fn assert_parity_for_store_validity(
    rows: &[&[u8]],
    validity: Option<&[u8]>,
    config: CodecConfig,
    needles: &[&[u8]],
    like_patterns: &[&[u8]],
) -> FrseBuf<Vec<u8>> {
    let codec = FrseCodec::with_config(config);
    let input = match validity {
        Some(v) => EncodeInput::slices(rows).with_validity(v),
        None => EncodeInput::slices(rows),
    };
    let buf = codec.encode_with(input).expect("encode");
    let eff_rows: Vec<&[u8]>;
    let expected = if config.store_validity() {
        RefRows { rows, validity }
    } else {
        eff_rows = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                if validity.is_none_or(|v| (v[i / 8] >> (i % 8)) & 1 != 0) {
                    r
                } else {
                    b"".as_slice()
                }
            })
            .collect();
        RefRows {
            rows: &eff_rows,
            validity: None,
        }
    };
    let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("open");
    assert_eq!(page.has_nulls(), expected.has_nulls());
    assert_decode_parity(&expected, page);
    assert_eq!(page.compute_min_max(), expected.min_max());
    let words = (expected.row_count() as usize).div_ceil(64);
    let sel_mask = vec![0xAAAA_AAAA_AAAA_AAAAu64; words];
    for &needle in needles {
        assert_needle_filter_parity(&expected, page, &sel_mask, needle);
    }
    assert_between_in_like_parity(&expected, page, needles, like_patterns);
    assert_pruner_zero_false_negatives(page, &expected, needles, like_patterns);
    buf
}

fn make_lcg_hex(state: &mut u64, len: usize) -> Vec<u8> {
    (0..len)
        .map(|_| {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            b"0123456789abcdef"[(*state >> 60) as usize]
        })
        .collect()
}

fn make_lcg_uuid(state: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    for pos in 0..36 {
        if matches!(pos, 8 | 13 | 18 | 23) {
            out.push(b'-');
        } else {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            out.push(b"0123456789abcdef"[(*state >> 60) as usize]);
        }
    }
    out
}

const TEST_CONST_PREFIX: &[u8] = b"https://const-pfx.example.org/v1/item/";

fn build_cp_raw_fixture(allow_empty_rows: bool, rng: &mut u64) -> (Vec<Vec<u8>>, Vec<u8>) {
    let mut storage: Vec<Vec<u8>> = Vec::with_capacity(192);
    let mut validity = vec![0xFFu8; 192usize.div_ceil(8)];
    for i in 0..192usize {
        if i % 11 == 0 {
            storage.push(Vec::new());
            validity[i >> 3] &= !(1u8 << (i & 7));
        } else if allow_empty_rows && i % 19 == 0 {
            storage.push(Vec::new());
        } else if i % 23 == 0 {
            storage.push(TEST_CONST_PREFIX.to_vec());
        } else {
            let mut row = TEST_CONST_PREFIX.to_vec();
            for _ in 0..24 {
                *rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                row.push((*rng >> 56) as u8);
            }
            storage.push(row);
        }
    }
    (storage, validity)
}

#[test]
fn const_prefix_direct_raw_matrix_parity_and_pruner_soundness() {
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    for allow_empty_rows in [false, true] {
        let (storage, validity) = build_cp_raw_fixture(allow_empty_rows, &mut rng);
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let needles: &[&[u8]] = &[
            b"",
            b"https://",
            TEST_CONST_PREFIX,
            refs[1],
            b"item/",
            b"https://const-pfx.example.org/v1/item/missing",
            b"zzzz",
        ];
        for store_validity in [true, false] {
            let cfg = CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(store_validity);
            let buf = assert_parity_for_store_validity(
                &refs,
                Some(&validity),
                cfg,
                needles,
                &[b"https://const-pfx%", b"%v1/item/%", b"%missing%"],
            );
            let page = buf.as_page();
            let flags = wire_flags(buf.as_bytes());
            let has_const_prefix = (flags & FLAG_HAS_CONST_PREFIX) != 0;
            let allows_empty = (flags & FLAG_CONST_PREFIX_ALLOWS_EMPTY) != 0;
            assert!(has_const_prefix);
            assert_eq!(page.anchor_mode(), AnchorMode::Direct);
            assert_eq!(page.residual_mode(), ResidualMode::Raw);
            let expect_allows_empty = allow_empty_rows || !store_validity;
            assert_eq!(allows_empty, expect_allows_empty);
            let raw_has_group_offsets = has_const_prefix
                && (page.has_nulls() || allows_empty)
                && crate::section_span(buf.as_bytes(), SLOT_RESIDUALS).is_some();
            assert!(raw_has_group_offsets);
            assert_eq!(page.prune().might_contain(b""), expect_allows_empty);
            assert_eq!(
                page.prune()
                    .might_contain_range(Bound::Unbounded, Bound::Excluded(TEST_CONST_PREFIX)),
                expect_allows_empty
            );
        }
    }
}

#[test]
fn const_prefix_exact_only_and_direct_symbol_parity() {
    // 1. All non-empty rows equal to `const_prefix` (`body_len == 0` -> Raw with 0-byte residuals).
    let mut exact_only: Vec<&[u8]> = vec![TEST_CONST_PREFIX; 128];
    exact_only[0] = b"";
    exact_only[64] = b"";
    let exact_buf = assert_parity_for_store_validity(
        &exact_only,
        None,
        CodecConfig::default().with_whole_dictionary(false),
        &[
            b"",
            TEST_CONST_PREFIX,
            b"https://const-pfx",
            b"https://const-pfx.example.org/v1/item/x",
        ],
        &[b"https://const-pfx%", b"%item/"],
    );
    let exact_flags = wire_flags(exact_buf.as_bytes());
    assert_ne!(exact_flags & FLAG_HAS_CONST_PREFIX, 0);
    assert_ne!(exact_flags & FLAG_CONST_PREFIX_ALLOWS_EMPTY, 0);
    assert_eq!(exact_buf.as_page().residual_mode(), ResidualMode::Raw);
    assert!(crate::section_span(exact_buf.as_bytes(), SLOT_RESIDUALS).is_none());

    // 2. Direct + const_prefix + Symbol (crossing `cp|body` needles <= 16 B and > 16 B).
    let cp_str = std::str::from_utf8(TEST_CONST_PREFIX).expect("ascii");
    let sym_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|i| {
            if i % 41 == 0 {
                TEST_CONST_PREFIX.to_vec()
            } else if i % 53 == 0 {
                Vec::new()
            } else {
                format!(
                    "{cp_str}order_{:05}_status_{}_payload_tag_{:02}",
                    i * 7,
                    ["ok", "retry", "pending", "failed"][i % 4],
                    i % 31
                )
                .into_bytes()
            }
        })
        .collect();
    let sym_refs: Vec<&[u8]> = sym_storage.iter().map(Vec::as_slice).collect();
    let sym_buf = assert_parity_for_store_validity(
        &sym_refs,
        None,
        CodecConfig::default().with_whole_dictionary(false),
        &[
            b"",
            TEST_CONST_PREFIX,
            b"v1/item/order_",
            b"example.org/v1/item/order_00007_status",
            b"const-pfx.example.org/v1/item",
            b"item/order_00014_status_pending_payload_tag_02",
            b"v1/item/",
        ],
        &[b"https://const-pfx%order_%status_ok%", b"%v1/item/order_%"],
    );
    assert_ne!(wire_flags(sym_buf.as_bytes()) & FLAG_HAS_CONST_PREFIX, 0);
    assert_eq!(sym_buf.as_page().residual_mode(), ResidualMode::Symbol);
}

#[test]
fn const_prefix_delta16_symbol_mid_group_exact_cp_and_nulls() {
    let cp_str = std::str::from_utf8(TEST_CONST_PREFIX).expect("ascii");
    let mut d16_storage: Vec<Vec<u8>> = Vec::with_capacity(640);
    let mut d16_val = vec![0xFFu8; 640usize.div_ceil(8)];
    for i in 0..640usize {
        let g = i / 16;
        let lane = i % 16;
        if lane == 2 {
            d16_storage.push(Vec::new());
            d16_val[i >> 3] &= !(1u8 << (i & 7));
        } else if lane == 5 {
            d16_storage.push(TEST_CONST_PREFIX.to_vec());
        } else if lane == 9 && g % 3 == 0 {
            d16_storage.push(Vec::new());
        } else {
            let tag = u32::try_from(g)
                .expect("g fits u32")
                .wrapping_mul(0x9E37_79B9);
            d16_storage.push(
                format!(
                    "{cp_str}tenant-{g:03}-{tag:08x}/shard-{g:03}/leaf-{lane:02}-val-{}.json",
                    (i * 13) % 97
                )
                .into_bytes(),
            );
        }
    }
    let d16_refs: Vec<&[u8]> = d16_storage.iter().map(Vec::as_slice).collect();
    for store_validity in [true, false] {
        let d16_buf = assert_parity_for_store_validity(
            &d16_refs,
            Some(&d16_val),
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(store_validity),
            &[
                b"",
                TEST_CONST_PREFIX,
                d16_refs[0],
                d16_refs[6],
                b"v1/item/tenant-000",
                b"example.org/v1/item/tenant-001",
                b"leaf-06-val-",
            ],
            &[b"https://const-pfx%shard-___/leaf-06%", b"%tenant-000%"],
        );
        assert_eq!(d16_buf.as_page().anchor_mode(), AnchorMode::Delta16);
        assert_ne!(wire_flags(d16_buf.as_bytes()) & FLAG_HAS_CONST_PREFIX, 0);
    }
}

#[test]
fn const_prefix_radix4_unlock_hex_urn_and_single_slash() {
    let mut rng = 0xA1B2_C3D4_E5F6_0718u64;
    let no_wd = CodecConfig::default().with_whole_dictionary(false);

    // 1. `"0x" + 64hex` -> Direct + const_prefix + Nibble16.
    let hex_storage: Vec<Vec<u8>> = (0..256)
        .map(|_| [b"0x".as_slice(), &make_lcg_hex(&mut rng, 64)].concat())
        .collect();
    let hex_refs: Vec<&[u8]> = hex_storage.iter().map(Vec::as_slice).collect();
    let hex_buf = assert_full_parity(
        &hex_refs,
        None,
        no_wd,
        &[b"0x", hex_refs[0], &hex_refs[1][..10], &hex_refs[2][60..]],
        &[b"0x%", b"%dead%"],
    );
    assert_ne!(wire_flags(hex_buf.as_bytes()) & FLAG_HAS_CONST_PREFIX, 0);
    assert_eq!(hex_buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(hex_buf.as_page().residual_mode(), ResidualMode::Nibble16);

    // 2. `"urn:uuid:" + uuid` and 1-byte `"/" + uuid` -> Direct + const_prefix + SkeletonNibble16.
    for pfx in [b"urn:uuid:".as_slice(), b"/".as_slice()] {
        let storage: Vec<Vec<u8>> = (0..256)
            .map(|_| [pfx, &make_lcg_uuid(&mut rng)].concat())
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let buf = assert_full_parity(
            &refs,
            None,
            no_wd,
            &[pfx, refs[0], &refs[3][..10], &refs[7][28..]],
            &[b"%-%"],
        );
        assert_ne!(wire_flags(buf.as_bytes()) & FLAG_HAS_CONST_PREFIX, 0);
        assert_eq!(
            buf.as_page().residual_mode(),
            ResidualMode::SkeletonNibble16
        );
    }
}

#[test]
fn const_prefix_radix64_unlock_and_ablation_toggle() {
    let mut rng = 0xA1B2_C3D4_E5F6_0718u64;
    let no_wd = CodecConfig::default().with_whole_dictionary(false);
    const B64URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let b64_storage: Vec<Vec<u8>> = (0..256)
        .map(|_| {
            let mut r = b"https://tokens.example.org/jwt/".to_vec();
            for _ in 0..32 {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                r.push(B64URL[(rng >> 58) as usize]);
            }
            r
        })
        .collect();
    let b64_refs: Vec<&[u8]> = b64_storage.iter().map(Vec::as_slice).collect();
    let b64_buf = assert_full_parity(
        &b64_refs,
        None,
        no_wd,
        &[
            b"https://tokens.example.org/jwt/",
            b64_refs[0],
            &b64_refs[4][25..39],
            &b64_refs[8][50..],
        ],
        &[b"https://tokens.example.org/jwt/%"],
    );
    assert_ne!(wire_flags(b64_buf.as_bytes()) & FLAG_HAS_CONST_PREFIX, 0);
    assert_eq!(b64_buf.as_page().residual_mode(), ResidualMode::Radix64);

    #[cfg(feature = "ablation")]
    {
        let disabled = FrseCodec::with_config(no_wd.with_prefix_framing_enabled(false))
            .encode(&b64_refs)
            .expect("encode disabled");
        let disabled_flags = wire_flags(disabled.as_bytes());
        assert_eq!(disabled_flags & FLAG_HAS_CONST_PREFIX, 0);
    }
}

fn build_nested_lp_fixture() -> (Vec<Vec<u8>>, Vec<u8>) {
    let base_a = "https://service.example.org/v1/";
    let child_a = "https://service.example.org/v1/orders/us-east-1/";
    let pfx_b = "arn:aws:lambda:us-west-2:123456789012:function:";
    let vocab: Vec<String> = (0..450usize)
        .map(|i| {
            let a = char::from(b'a' + u8::try_from(i % 26).expect("mod 26"));
            let b = char::from(b'a' + u8::try_from((i / 26) % 26).expect("div 26"));
            let c = char::from(b'A' + u8::try_from((i * 7) % 26).expect("mul 7"));
            format!("{a}{b}{c}_{i:03}_tok")
        })
        .collect();
    let mut rng = 0x1234_ABCD_5678_EF90u64;
    let mut storage: Vec<Vec<u8>> = Vec::with_capacity(3200);
    let mut validity = vec![0xFFu8; 3200usize.div_ceil(8)];
    for i in 0..3200usize {
        if i % 59 == 0 {
            storage.push(Vec::new());
            validity[i >> 3] &= !(1u8 << (i & 7));
        } else if i % 71 == 0 {
            storage.push(Vec::new());
        } else if i % 43 == 0 {
            storage.push(child_a.as_bytes().to_vec());
        } else {
            let p = match i % 5 {
                0 => base_a,
                1 | 2 => child_a,
                3 => pfx_b,
                _ => "unmatched/",
            };
            let mut row = p.as_bytes().to_vec();
            for w_idx in 0..5 {
                if w_idx > 0 {
                    row.push(b' ');
                }
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                row.extend_from_slice(vocab[((rng >> 33) as usize) % vocab.len()].as_bytes());
            }
            storage.push(row);
        }
    }
    (storage, validity)
}

#[test]
fn symbol_long_prefix_u8_u12_nested_full_parity() {
    let (storage, validity) = build_nested_lp_fixture();
    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let needles: &[&[u8]] = &[
        b"",
        b"https://service.example.org/v1/",
        b"https://service.example.org/v1/orders/us-east-1/",
        b"arn:aws:lambda:us-west-2:123456789012:function:",
        b"example.org/v1/orders/",
        b"us-east-1/",
        b"function:",
        refs[1],
        refs[4],
        b"unmatched/",
        b"MISSING_SENTINEL",
    ];
    let likes: &[&[u8]] = &[
        b"https://service.example.org/v1/orders/%",
        b"arn:aws:lambda:%_tok%",
        b"%us-east-1/%",
        b"%MISSING%",
    ];
    let mut configs: Vec<(CodecConfig, u8)> = Vec::new();
    #[cfg(feature = "ablation")]
    configs.push((crate::test_config(256, 2).with_whole_dictionary(false), 0u8)); // U8
    configs.push((CodecConfig::default().with_whole_dictionary(false), 1u8)); // U12

    for (cfg, want_width_tag) in configs {
        let buf = assert_parity_for_store_validity(&refs, Some(&validity), cfg, needles, likes);
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Symbol);
        let sym_wire = symbol_table_wire(buf.as_bytes());
        // SymbolTable wire header: u16 body_count, u8 width_tag (bit 7 = HAS_LONG_PREFIXES,
        // bit 6 = SHARED_POOL_FLAG, bits 0..6 = width), followed by u16 prefix_count when bit 7 is set.
        let width_tag = sym_wire[2];
        assert_eq!(width_tag & 0x3F, want_width_tag);
        assert_ne!(width_tag & 0x80, 0, "expected LongPrefix tier");
        let prefix_count = u16::from_le_bytes([sym_wire[3], sym_wire[4]]);
        assert!(prefix_count >= 2);
    }
}

#[test]
fn whole_dict_const_prefix_with_empty_and_exact_cp_bsearch() {
    let cp = "https://bsearch-cp.example.org/assets/v1/";
    let mut dict_vals: Vec<String> = Vec::with_capacity(130);
    dict_vals.push(String::new()); // entry 0: valid empty ""
    dict_vals.push(cp.to_string()); // entry 1: exact const_prefix match (`body_len == 0`)
    for i in 0..128usize {
        dict_vals.push(format!(
            "{cp}item-{i:04}-payload-hash-{:04x}",
            (i * 37) & 0xFFFF
        ));
    }
    let rows: Vec<&[u8]> = (0..2048usize)
        .map(|r| dict_vals[(r * 17 + r / 11) % dict_vals.len()].as_bytes())
        .collect();
    let needles: &[&[u8]] = &[
        b"",
        cp.as_bytes(),
        dict_vals[2].as_bytes(),
        dict_vals[65].as_bytes(),
        dict_vals[129].as_bytes(),
        b"https://bsearch-cp.example.org/assets/v1/item-0000-missing",
        b"https://bsearch-cp.example.org/",
        b"aaa_before_cp",
        b"zzz_after_cp",
    ];
    let buf = assert_full_parity(
        &rows,
        None,
        CodecConfig::default(),
        needles,
        &[b"https://bsearch-cp%item-00%", b"%payload-hash-%", b""],
    );
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);
    let dict_wire = dict_page_wire(buf.as_bytes());
    let dict_flags = wire_flags(dict_wire);
    assert_ne!(dict_flags & FLAG_SORTED_UNIQUE, 0);
    assert_ne!(dict_flags & FLAG_HAS_CONST_PREFIX, 0);
    assert_ne!(dict_flags & FLAG_CONST_PREFIX_ALLOWS_EMPTY, 0);
    let wd = page.whole_dictionary().expect("wd");
    assert!(wd.flat_bytes_range().is_none());
    assert!(wd.dictionary_data().is_none());
}

fn assert_symbol_range_parity(label: &str, page: FrsePage<'_>, expected: &[&[u8]], val: &[u8]) {
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    for range in [
        0..512u32,
        3..275,
        16..500,
        17..499,
        63..200,
        100..112,
        500..512,
    ] {
        page.decode()
            .range(range.clone(), &mut data, &mut offsets)
            .expect("range decode");
        assert_eq!(offsets.len(), (range.end - range.start) as usize + 1);
        for (local, abs_row) in (range.start as usize..range.end as usize).enumerate() {
            let got = &data[offsets[local] as usize..offsets[local + 1] as usize];
            let want = if ((val[abs_row >> 3] >> (abs_row & 7)) & 1) != 0 {
                expected[abs_row]
            } else {
                &b""[..]
            };
            assert_eq!(got, want, "{label} range={range:?} row={abs_row}");
        }
    }
}

#[test]
fn symbol_decode_4q_const_prefix_unaligned_ranges() {
    let no_wd = CodecConfig::default().with_whole_dictionary(false);
    let cp = "https://shared-const-prefix.internal.example/v3/stream/";
    let mut cp_storage: Vec<Vec<u8>> = Vec::with_capacity(512);
    let mut validity = vec![0xFFu8; 512usize.div_ceil(8)];
    for i in 0..512usize {
        if i % 31 == 0 {
            cp_storage.push(Vec::new());
            validity[i >> 3] &= !(1u8 << (i & 7));
        } else if i % 47 == 0 {
            cp_storage.push(Vec::new());
        } else if i % 53 == 0 {
            cp_storage.push(cp.as_bytes().to_vec());
        } else {
            cp_storage.push(
                format!(
                    "{cp}event_{}_region_{}_user_{:05}_note_{}",
                    ["click", "view", "buy", "cancel"][i % 4],
                    ["us-east", "eu-west", "ap-south"][(i * 3) % 3],
                    (i * 19) % 4096,
                    ["alpha", "bravo", "charlie", "delta"][(i * 7) % 4]
                )
                .into_bytes(),
            );
        }
    }
    let cp_refs: Vec<&[u8]> = cp_storage.iter().map(Vec::as_slice).collect();
    let cp_buf = FrseCodec::with_config(no_wd)
        .encode_with(EncodeInput::slices(&cp_refs).with_validity(&validity))
        .expect("encode cp+Direct+Symbol");
    let page = cp_buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Direct);
    assert_ne!(wire_flags(cp_buf.as_bytes()) & FLAG_HAS_CONST_PREFIX, 0);
    assert_eq!(page.residual_mode(), ResidualMode::Symbol);
    assert_symbol_range_parity("cp_direct_symbol", page, &cp_refs, &validity);
}

#[test]
fn symbol_decode_4q_delta16_unaligned_ranges() {
    let no_wd = CodecConfig::default().with_whole_dictionary(false);
    let tails = [
        "summary_report.parquet",
        "metrics_rollup_hourly.json",
        "events_stream_v2.arrow",
        "audit_snapshot.csv",
    ];
    let mut d16_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|i| {
            let grp = i / 8;
            let tail = tails[(i * 7 + grp) % tails.len()];
            format!(
                "/var/warehouse/prod/org-{grp:03}_cluster-{:02}/workspace-{grp:03}/partition-{:02}/leaf-{}_{tail}",
                (grp * 13) % 97,
                i % 8,
                if i % 5 == 0 { i - (i % 4) } else { i }
            )
            .into_bytes()
        })
        .collect();
    d16_storage.sort();
    let mut d16_validity = vec![0xFFu8; 512usize.div_ceil(8)];
    for i in (0..512usize).step_by(37) {
        d16_storage[i].clear();
        d16_validity[i >> 3] &= !(1u8 << (i & 7));
    }
    let d16_refs: Vec<&[u8]> = d16_storage.iter().map(Vec::as_slice).collect();
    let d16_buf = FrseCodec::with_config(no_wd)
        .encode_with(EncodeInput::slices(&d16_refs).with_validity(&d16_validity))
        .expect("encode Delta16+Symbol");
    let page = d16_buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Delta16);
    assert_eq!(page.residual_mode(), ResidualMode::Symbol);
    assert_symbol_range_parity("delta16_symbol", page, &d16_refs, &d16_validity);
}

#[test]
fn page_decoder_all_views_and_range_views_match_flat_decode() {
    fn resolve_view(view: u128, buf: &[u8], expected_buf_id: u32) -> Vec<u8> {
        let raw = view.to_le_bytes();
        let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if len <= 12 {
            assert_eq!(&raw[4 + len..16], &vec![0u8; 12 - len][..]);
            raw[4..4 + len].to_vec()
        } else {
            let prefix = &raw[4..8];
            let buf_id = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            let off = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
            assert_eq!(buf_id, expected_buf_id);
            let slice = &buf[off..off + len];
            assert_eq!(&slice[..4], prefix);
            slice.to_vec()
        }
    }

    // 1. Short-only (<= 12 B) -> has_outlined == false, output cleared.
    let short_rows: Vec<&[u8]> = vec![b"", b"a", b"hello", b"123456789012"];
    let short_buf = FrseCodec::default().encode(&short_rows).expect("short");
    let mut out = Vec::new();
    let mut views = Vec::new();
    let has_outlined = short_buf
        .as_page()
        .decode()
        .all_views(7, &mut out, &mut views);
    assert!(!has_outlined);
    assert!(out.is_empty());
    let decoded: Vec<Vec<u8>> = views.iter().map(|&v| resolve_view(v, &out, 7)).collect();
    let expected: Vec<Vec<u8>> = short_rows.iter().map(|s| s.to_vec()).collect();
    assert_eq!(decoded, expected);

    // 2. Multi-tile (> 1024 rows) Symbol page with const_prefix + range_views with non-zero buffer_id.
    let urls: Vec<Vec<u8>> = (0u64..1500)
        .map(|i| {
            let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
            format!(
                "https://cdn.example.com/v2/region-{}/item-{:06}?ref=home",
                h % 19,
                h % 1_000_000,
            )
            .into_bytes()
        })
        .collect();
    let url_refs: Vec<&[u8]> = urls.iter().map(Vec::as_slice).collect();
    let url_buf = FrseCodec::default().encode(&url_refs).expect("urls");
    let url_has_outlined = url_buf
        .as_page()
        .decode()
        .range_views(123..1357, 3, &mut out, &mut views)
        .expect("range_views");
    assert!(url_has_outlined);
    let url_decoded: Vec<Vec<u8>> = views.iter().map(|&v| resolve_view(v, &out, 3)).collect();
    assert_eq!(url_decoded, urls[123..1357]);

    // 3. Out-of-bounds range returns RangeOutOfBounds.
    assert!(
        url_buf
            .as_page()
            .decode()
            .range_views(1400..1600, 0, &mut out, &mut views)
            .is_err()
    );
}

fn reference_views_from_flat(
    flat_data: &[u8],
    flat_offsets: &[u32],
    buffer_id: u32,
) -> (Vec<u128>, bool) {
    let mut views = Vec::with_capacity(flat_offsets.len().saturating_sub(1));
    let mut has_outlined = false;
    for w in flat_offsets.windows(2) {
        let s = w[0] as usize;
        let e = w[1] as usize;
        let bytes = &flat_data[s..e];
        let len = bytes.len();
        if len <= 12 {
            let mut raw = [0u8; 16];
            raw[..4].copy_from_slice(&u32::try_from(len).unwrap().to_le_bytes());
            raw[4..4 + len].copy_from_slice(bytes);
            views.push(u128::from_le_bytes(raw));
        } else {
            has_outlined = true;
            let prefix = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let view = u128::from(u32::try_from(len).unwrap())
                | (u128::from(prefix) << 32)
                | (u128::from(buffer_id) << 64)
                | (u128::from(w[0]) << 96);
            views.push(view);
        }
    }
    (views, has_outlined)
}

fn assert_views_resolve_to_flat(
    label: &str,
    (views, view_data, has_outlined): (&[u128], &[u8], bool),
    (flat_data, flat_offsets): (&[u8], &[u32]),
    buffer_id: u32,
) {
    assert_eq!(views.len() + 1, flat_offsets.len(), "{label}: views len");
    let mut any_outlined = false;
    for (i, &view) in views.iter().enumerate() {
        let expected = &flat_data[flat_offsets[i] as usize..flat_offsets[i + 1] as usize];
        let b = view.to_le_bytes();
        let len = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        assert_eq!(len, expected.len(), "{label}: row {i} len");
        if len <= 12 {
            assert_eq!(&b[4..4 + len], expected, "{label}: row {i} inline bytes");
            assert!(
                b[4 + len..16].iter().all(|&x| x == 0),
                "{label}: row {i} inline padding non-zero"
            );
        } else {
            any_outlined = true;
            assert!(has_outlined, "{label}: row {i} outlined but flag false");
            assert_eq!(&b[4..8], &expected[..4], "{label}: row {i} prefix");
            let got_buf = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
            let got_off = u32::from_le_bytes([b[12], b[13], b[14], b[15]]) as usize;
            assert_eq!(got_buf, buffer_id, "{label}: row {i} buffer_id");
            assert_eq!(
                &view_data[got_off..got_off + len],
                expected,
                "{label}: row {i} outlined bytes"
            );
        }
    }
    assert_eq!(has_outlined, any_outlined, "{label}: has_outlined");
}

fn assert_indices_views_parity(label: &str, page: FrsePage<'_>, row_ids: &[u32], buffer_id: u32) {
    let dec = page.decode();
    let is_wd = page.anchor_mode() == AnchorMode::WholeDictionary;
    let mut flat_data = Vec::new();
    let mut flat_offsets = Vec::new();
    dec.indices(row_ids, &mut flat_data, &mut flat_offsets)
        .unwrap_or_else(|e| panic!("{label}: indices failed: {e}"));
    let (expected_views, expected_outlined) =
        reference_views_from_flat(&flat_data, &flat_offsets, buffer_id);

    // Fresh empty buffers: also verify inline-only selections never allocate `output`.
    let mut view_data = Vec::new();
    let mut views = Vec::new();
    let has_outlined = dec
        .indices_views(row_ids, buffer_id, &mut view_data, &mut views)
        .unwrap_or_else(|e| panic!("{label}: indices_views failed: {e}"));
    assert_eq!(has_outlined, expected_outlined, "{label}: has_outlined");
    assert_views_resolve_to_flat(
        label,
        (&views, &view_data, has_outlined),
        (&flat_data, &flat_offsets),
        buffer_id,
    );
    if has_outlined {
        if !is_wd {
            assert_eq!(views, expected_views, "{label}: views bit-for-bit");
            assert_eq!(view_data, flat_data, "{label}: output bytes");
        }
    } else {
        assert_eq!(views, expected_views, "{label}: inline views bit-for-bit");
        assert!(view_data.is_empty(), "{label}: inline-only output cleared");
        assert_eq!(
            view_data.capacity(),
            0,
            "{label}: inline-only indices_views must not allocate output"
        );
    }

    // Reused dirty buffers must produce identical results and clear stale bytes.
    let mut dirty_data = vec![0xDEu8; 64];
    let mut dirty_views = vec![0xDEAD_BEEFu128; 16];
    let has_outlined_dirty = dec
        .indices_views(row_ids, buffer_id, &mut dirty_data, &mut dirty_views)
        .unwrap_or_else(|e| panic!("{label}: dirty indices_views failed: {e}"));
    assert_eq!(has_outlined_dirty, expected_outlined, "{label}: dirty flag");
    assert_eq!(dirty_views, views, "{label}: dirty views");
    if has_outlined_dirty {
        assert_eq!(dirty_data, view_data, "{label}: dirty output bytes");
    } else {
        assert!(dirty_data.is_empty(), "{label}: dirty inline output empty");
    }
}

fn assert_range_views_parity(
    label: &str,
    page: FrsePage<'_>,
    range: std::ops::Range<u32>,
    buffer_id: u32,
    expect_zero_alloc_inline: bool,
) {
    let dec = page.decode();
    let is_wd = page.anchor_mode() == AnchorMode::WholeDictionary;
    let mut flat_data = Vec::new();
    let mut flat_offsets = Vec::new();
    dec.range(range.clone(), &mut flat_data, &mut flat_offsets)
        .unwrap_or_else(|e| panic!("{label}: range failed: {e}"));
    let (expected_views, expected_outlined) =
        reference_views_from_flat(&flat_data, &flat_offsets, buffer_id);

    let mut view_data = Vec::new();
    let mut views = Vec::new();
    let has_outlined = dec
        .range_views(range, buffer_id, &mut view_data, &mut views)
        .unwrap_or_else(|e| panic!("{label}: range_views failed: {e}"));
    assert_eq!(has_outlined, expected_outlined, "{label}: has_outlined");
    assert_views_resolve_to_flat(
        label,
        (&views, &view_data, has_outlined),
        (&flat_data, &flat_offsets),
        buffer_id,
    );
    if has_outlined {
        if !is_wd {
            assert_eq!(views, expected_views, "{label}: views bit-for-bit");
            assert_eq!(view_data, flat_data, "{label}: output bytes");
        }
    } else {
        assert_eq!(views, expected_views, "{label}: inline views bit-for-bit");
        assert!(view_data.is_empty(), "{label}: inline-only output cleared");
        if expect_zero_alloc_inline {
            assert_eq!(
                view_data.capacity(),
                0,
                "{label}: O(1) inline-only range_views must not allocate output"
            );
        }
    }
}

#[test]
fn page_decoder_indices_views_parity_framed_and_edge_cases() {
    let no_wd = CodecConfig::default().with_whole_dictionary(false);

    // 1. Empty / all-null / all-empty pages.
    let empty_buf = FrseCodec::default().encode(&[] as &[&[u8]]).unwrap();
    assert_indices_views_parity("empty_0rows", empty_buf.as_page(), &[], 0);
    assert!(matches!(
        empty_buf
            .as_page()
            .decode()
            .indices_views(&[0], 0, &mut Vec::new(), &mut Vec::new()),
        Err(frse::FrseError::IdOutOfBounds { id: 0 })
    ));

    let empty_rows: Vec<&[u8]> = vec![b""; 20];
    let all_empty_buf = FrseCodec::default().encode(&empty_rows).unwrap();
    assert_eq!(all_empty_buf.as_page().residual_mode(), ResidualMode::Empty);
    assert_indices_views_parity("all_empty", all_empty_buf.as_page(), &[19, 0, 5, 5], 9);

    let all_null_val = [0u8; 3];
    let all_null_buf = FrseCodec::default()
        .encode_with(EncodeInput::slices(&empty_rows).with_validity(&all_null_val))
        .unwrap();
    assert!(all_null_buf.as_page().all_null());
    assert_indices_views_parity("all_null", all_null_buf.as_page(), &[10, 0, 19], 3);

    // 2. Direct + Raw: mixed inline (0..=12 B) and outlined (> 12 B), including 12B->3B->0B->1B->12B.
    let raw_storage: Vec<Vec<u8>> = vec![
        b"123456789012".to_vec(),
        b"xyz".to_vec(),
        b"".to_vec(),
        b"a".to_vec(),
        b"abcdefghijkl".to_vec(),
        b"high-entropy-outlined-\xF0\x9F\x9A\x80-payload-01".to_vec(),
        b"short-12byte".to_vec(),
        b"Z9#kL!qW8@mN2$pR5%vT7^yU0&bC4*dF".to_vec(),
        b"hi".to_vec(),
        b"".to_vec(), // NULL
    ];
    let raw_val = [0xFFu8, 0x01u8]; // row 9 is NULL
    let raw_refs: Vec<&[u8]> = raw_storage.iter().map(Vec::as_slice).collect();
    let raw_buf = FrseCodec::with_config(no_wd)
        .encode_with(EncodeInput::slices(&raw_refs).with_validity(&raw_val))
        .unwrap();
    assert_eq!(raw_buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(raw_buf.as_page().residual_mode(), ResidualMode::Raw);
    assert_indices_views_parity("raw_empty_ids", raw_buf.as_page(), &[], 5);
    assert_indices_views_parity(
        "raw_inline_only",
        raw_buf.as_page(),
        &[0, 1, 2, 3, 4, 6, 8, 9, 0],
        5,
    );
    assert_indices_views_parity("raw_outlined_only", raw_buf.as_page(), &[7, 5, 7], 11);
    assert_indices_views_parity(
        "raw_mixed",
        raw_buf.as_page(),
        &[9, 0, 5, 1, 2, 7, 3, 4, 8, 5],
        42,
    );

    // Out-of-bounds id must return IdOutOfBounds without mutating caller buffers.
    let mut keep_data = vec![1, 2, 3];
    let mut keep_views = vec![99u128];
    let oob =
        raw_buf
            .as_page()
            .decode()
            .indices_views(&[0, 10, 1], 0, &mut keep_data, &mut keep_views);
    assert!(matches!(
        oob,
        Err(frse::FrseError::IdOutOfBounds { id: 10 })
    ));
    assert_eq!(keep_data, vec![1, 2, 3]);
    assert_eq!(keep_views, vec![99u128]);
}

#[test]
fn page_decoder_indices_views_parity_symbol_and_radix() {
    let no_wd = CodecConfig::default().with_whole_dictionary(false);

    // 1. Direct + Symbol (U8 and U12) with mixed inline & outlined rows + nulls.
    let vocab: Vec<String> = (0..420usize)
        .map(|i| {
            let a = char::from(b'a' + u8::try_from(i % 26).unwrap());
            let b = char::from(b'a' + u8::try_from((i / 26) % 26).unwrap());
            let c = char::from(b'A' + u8::try_from((i * 7) % 26).unwrap());
            format!("{a}{b}{c}_{i:03}_tok")
        })
        .collect();
    let mut st = 0x5EED_CAFE_1234_5678u64;
    let mut next_idx = |bound: usize| -> usize {
        st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((st >> 33) % u64::try_from(bound).unwrap()).unwrap()
    };
    let mut sym_storage: Vec<Vec<u8>> = Vec::with_capacity(2048);
    let mut sym_val = vec![0xFFu8; 2048usize.div_ceil(8)];
    for i in 0..2048usize {
        if i % 37 == 0 {
            sym_storage.push(Vec::new());
            sym_val[i >> 3] &= !(1u8 << (i & 7));
        } else if i % 11 == 0 {
            sym_storage.push(format!("s{:03}", i % 997).into_bytes());
        } else {
            sym_storage.push(
                format!(
                    "{} {} {} {}",
                    vocab[next_idx(vocab.len())],
                    vocab[next_idx(vocab.len())],
                    vocab[next_idx(vocab.len())],
                    vocab[next_idx(vocab.len())],
                )
                .into_bytes(),
            );
        }
    }
    let sym_refs: Vec<&[u8]> = sym_storage.iter().map(Vec::as_slice).collect();
    let mut sym_bufs: Vec<(&str, frse::FrseBuf<Vec<u8>>)> = Vec::new();
    #[cfg(feature = "ablation")]
    {
        let sym_u8_buf = FrseCodec::with_config(no_wd.with_symbols_max(256).unwrap())
            .encode_with(EncodeInput::slices(&sym_refs).with_validity(&sym_val))
            .unwrap();
        assert_eq!(sym_u8_buf.as_page().residual_mode(), ResidualMode::Symbol);
        sym_bufs.push(("sym_u8", sym_u8_buf));
    }
    let sym_u12_buf = FrseCodec::with_config(no_wd)
        .encode_with(EncodeInput::slices(&sym_refs).with_validity(&sym_val))
        .unwrap();
    assert_eq!(sym_u12_buf.as_page().residual_mode(), ResidualMode::Symbol);
    sym_bufs.push(("sym_u12", sym_u12_buf));
    let sym_inline_ids: Vec<u32> = (0..2048u32)
        .filter(|&i| i % 11 == 0 || i % 37 == 0)
        .rev()
        .take(80)
        .collect();
    let sym_mixed_ids: Vec<u32> = vec![2047, 0, 11, 37, 63, 64, 65, 512, 1023, 1024, 11, 2000];
    for (name, buf) in &sym_bufs {
        assert_indices_views_parity(&format!("{name}_inline"), buf.as_page(), &sym_inline_ids, 2);
        assert_indices_views_parity(&format!("{name}_mixed"), buf.as_page(), &sym_mixed_ids, 17);
    }

    // 2. Direct + Radix (Nibble16, SkeletonNibble16, Radix64).
    let mut rng = 0x1122_3344_5566_7788u64;
    let hex_storage: Vec<Vec<u8>> = (0..256)
        .map(|i| {
            if i == 19 {
                b"short".to_vec()
            } else {
                make_lcg_hex(&mut rng, 32)
            }
        })
        .collect();
    let hex_refs: Vec<&[u8]> = hex_storage.iter().map(Vec::as_slice).collect();
    let nib_buf = FrseCodec::with_config(no_wd).encode(&hex_refs).unwrap();
    assert_eq!(nib_buf.as_page().residual_mode(), ResidualMode::Nibble16);
    assert_indices_views_parity("nib16_inline", nib_buf.as_page(), &[19, 19], 4);
    assert_indices_views_parity(
        "nib16_mixed",
        nib_buf.as_page(),
        &[255, 19, 0, 64, 63, 128],
        4,
    );

    let uuid_storage: Vec<Vec<u8>> = (0..256)
        .map(|_| {
            let h = make_lcg_hex(&mut rng, 32);
            let s = std::str::from_utf8(&h).unwrap();
            format!(
                "{}-{}-{}-{}-{}",
                &s[0..8],
                &s[8..12],
                &s[12..16],
                &s[16..20],
                &s[20..32]
            )
            .into_bytes()
        })
        .collect();
    let uuid_refs: Vec<&[u8]> = uuid_storage.iter().map(Vec::as_slice).collect();
    let skel_buf = FrseCodec::with_config(no_wd).encode(&uuid_refs).unwrap();
    assert_eq!(
        skel_buf.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    assert_indices_views_parity("skel16", skel_buf.as_page(), &[255, 17, 0, 127, 17, 64], 8);

    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let b64_storage: Vec<Vec<u8>> = (0..256)
        .map(|_| {
            (0..28)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    B64[usize::try_from((rng >> 58) & 63).unwrap()]
                })
                .collect()
        })
        .collect();
    let b64_refs: Vec<&[u8]> = b64_storage.iter().map(Vec::as_slice).collect();
    let r64_buf = FrseCodec::with_config(no_wd).encode(&b64_refs).unwrap();
    assert_eq!(r64_buf.as_page().residual_mode(), ResidualMode::Radix64);
    assert_indices_views_parity("radix64", r64_buf.as_page(), &[200, 1, 0, 255, 65, 64], 6);
}

#[test]
fn page_decoder_indices_views_parity_delta16_row_lz_and_whole_dict() {
    let no_wd = CodecConfig::default().with_whole_dictionary(false);

    // 1. Delta16 + Symbol and Delta16 + Radix.
    let mut d16_sym_storage: Vec<String> = (0..640usize)
        .map(|i| {
            let g = i / 16;
            let lane = i % 16;
            let tag = u32::try_from(g).unwrap().wrapping_mul(0x9E37_79B9);
            format!(
                "https://storage.example.org/tenant-{g:03}-{tag:08x}/shard-{g:03}-{:08x}/leaf-{lane:02}-val-{}.parquet",
                tag.rotate_left(13),
                (i * 13) % 97
            )
        })
        .collect();
    d16_sym_storage.sort();
    let d16_sym_refs: Vec<&[u8]> = d16_sym_storage.iter().map(String::as_bytes).collect();
    let d16_sym_buf = FrseCodec::with_config(no_wd).encode(&d16_sym_refs).unwrap();
    assert_eq!(d16_sym_buf.as_page().anchor_mode(), AnchorMode::Delta16);
    assert_eq!(d16_sym_buf.as_page().residual_mode(), ResidualMode::Symbol);
    assert_indices_views_parity(
        "delta16_symbol",
        d16_sym_buf.as_page(),
        &[639, 15, 0, 16, 17, 31, 63, 64, 300, 17],
        12,
    );

    let mut d16_rad_storage: Vec<String> = (0..512usize)
        .map(|i| {
            let bucket = i / 8;
            let mix = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x1234_5678_9ABC_DEF0);
            let digits = format!("{mix:020}{:04}", (mix >> 17) % 10_000);
            let len = 20 + (i % 5);
            format!("aaaa-{bucket:03}-bbbb-{bucket:04}-cccc-{}", &digits[..len])
        })
        .collect();
    d16_rad_storage.sort();
    let d16_rad_refs: Vec<&[u8]> = d16_rad_storage.iter().map(String::as_bytes).collect();
    let d16_rad_buf = FrseCodec::with_config(no_wd).encode(&d16_rad_refs).unwrap();
    assert_eq!(d16_rad_buf.as_page().anchor_mode(), AnchorMode::Delta16);
    assert_eq!(
        d16_rad_buf.as_page().residual_mode(),
        ResidualMode::Nibble16
    );
    assert_indices_views_parity(
        "delta16_radix",
        d16_rad_buf.as_page(),
        &[511, 15, 16, 1, 0, 257, 15],
        13,
    );

    // 2. RowLz (long repetitive JSON records).
    let lz_storage: Vec<Vec<u8>> = (0..128usize)
        .map(|i| {
            let org = format!("organization-{:03}", i % 19);
            let repo = format!("cloud-service-mesh-gateway-{:02}", i % 13);
            let mut s = format!(
                "{{\"event_id\":{i:06},\"repository\":\"https://github.com/{org}/{repo}\",\"commits\":["
            );
            for c in 0..6usize {
                if c > 0 {
                    s.push(',');
                }
                let h = (i * 31 + c).wrapping_mul(2_654_435_761);
                s.push_str(&format!(
                    "{{\"sha\":\"{h:08x}\",\"author\":\"release-bot@{org}.example.org\",\
                     \"url\":\"https://api.github.com/repos/{org}/{repo}/commits/{h:08x}\",\
                     \"html_url\":\"https://github.com/{org}/{repo}/commit/{h:08x}\"}}"
                ));
            }
            s.push_str("]}");
            s.into_bytes()
        })
        .collect();
    let lz_refs: Vec<&[u8]> = lz_storage.iter().map(Vec::as_slice).collect();
    let lz_buf = FrseCodec::with_config(no_wd).encode(&lz_refs).unwrap();
    assert_eq!(lz_buf.as_page().residual_mode(), ResidualMode::RowLz);
    assert_indices_views_parity("row_lz", lz_buf.as_page(), &[127, 0, 63, 64, 5, 127], 14);

    // 3. WholeDictionary: flat uncompressed and compressed dictionaries, sparse & dense.
    let wd_flat_vocab: [&[u8]; 8] = [
        b"",
        b"US",
        b"123456789012",
        b"GB",
        b"outlined-dict-value-alpha",
        b"DE",
        b"outlined-dict-value-beta-long",
        b"FR",
    ];
    let mut wd_flat_rows: Vec<&[u8]> = Vec::with_capacity(512);
    let mut wd_flat_val = vec![0xFFu8; 512usize.div_ceil(8)];
    for i in 0..512usize {
        if i % 19 == 0 {
            wd_flat_rows.push(b"");
            wd_flat_val[i >> 3] &= !(1u8 << (i & 7));
        } else {
            wd_flat_rows.push(wd_flat_vocab[i % wd_flat_vocab.len()]);
        }
    }
    let wd_flat_buf = FrseCodec::default()
        .encode_with(EncodeInput::slices(&wd_flat_rows).with_validity(&wd_flat_val))
        .unwrap();
    assert_eq!(
        wd_flat_buf.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert!(
        wd_flat_buf
            .as_page()
            .whole_dictionary()
            .unwrap()
            .dictionary_data()
            .is_some(),
        "expected flat WholeDictionary"
    );
    let wd_inline_ids: Vec<u32> = (0..512u32)
        .filter(|&i| i % 19 == 0 || wd_flat_vocab[(i as usize) % wd_flat_vocab.len()].len() <= 12)
        .collect();
    let wd_sparse_ids = vec![511, 0, 4, 6, 19, 2, 1, 6, 38];
    let wd_dense_ids: Vec<u32> = (0..512u32).rev().collect();
    assert_indices_views_parity(
        "wd_flat_inline_dense",
        wd_flat_buf.as_page(),
        &wd_inline_ids,
        21,
    );
    assert_indices_views_parity(
        "wd_flat_inline_sparse",
        wd_flat_buf.as_page(),
        &wd_inline_ids[..6],
        21,
    );
    assert_indices_views_parity("wd_flat_sparse", wd_flat_buf.as_page(), &wd_sparse_ids, 22);
    assert_indices_views_parity("wd_flat_dense", wd_flat_buf.as_page(), &wd_dense_ids, 23);

    let comp_vocab: Vec<Vec<u8>> = (0..80usize)
        .map(|i| {
            if i < 8 {
                format!("k{i:02}").into_bytes()
            } else {
                format!(
                    "https://cdn.example.org/assets/v4/shard-{:02}/bundle-{:04}.js",
                    i / 8,
                    i
                )
                .into_bytes()
            }
        })
        .collect();
    let wd_comp_rows: Vec<&[u8]> = (0..1024usize)
        .map(|i| comp_vocab[i % comp_vocab.len()].as_slice())
        .collect();
    let wd_comp_buf = FrseCodec::default().encode(&wd_comp_rows).unwrap();
    assert_eq!(
        wd_comp_buf.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert!(
        wd_comp_buf
            .as_page()
            .whole_dictionary()
            .unwrap()
            .dictionary_data()
            .is_none(),
        "expected compressed WholeDictionary"
    );
    let comp_inline_sparse: Vec<u32> = (0..10u32).map(|k| k * 80 + (k % 8)).collect();
    let comp_inline_dense: Vec<u32> = (0..1024u32).filter(|&i| (i % 80) < 8).collect();
    let comp_mixed_sparse = vec![0, 10, 79, 80, 500, 1023, 10];
    let comp_mixed_dense: Vec<u32> = (0..200u32).map(|i| (i * 7) % 1024).collect();
    assert_indices_views_parity(
        "wd_comp_inline_sparse",
        wd_comp_buf.as_page(),
        &comp_inline_sparse,
        31,
    );
    assert_indices_views_parity(
        "wd_comp_inline_dense",
        wd_comp_buf.as_page(),
        &comp_inline_dense,
        32,
    );
    assert_indices_views_parity(
        "wd_comp_mixed_sparse",
        wd_comp_buf.as_page(),
        &comp_mixed_sparse,
        33,
    );
    assert_indices_views_parity(
        "wd_comp_mixed_dense",
        wd_comp_buf.as_page(),
        &comp_mixed_dense,
        34,
    );
}

#[test]
fn page_decoder_range_views_hoisted_delta16_and_inline_only_fast_path() {
    let no_wd = CodecConfig::default().with_whole_dictionary(false);

    // 1. Multi-tile (> 2048 rows) Delta16 + Symbol with const_prefix & nulls, aligned & unaligned.
    let n = 2300usize;
    let mut d16_sym_storage: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut d16_sym_val = vec![0xFFu8; n.div_ceil(8)];
    for i in 0..n {
        let g = i / 16;
        let lane = i % 16;
        if lane == 3 && g % 5 == 0 {
            d16_sym_storage.push(Vec::new());
            d16_sym_val[i >> 3] &= !(1u8 << (i & 7));
        } else {
            let tag = u32::try_from(g).unwrap().wrapping_mul(0x9E37_79B9);
            d16_sym_storage.push(
                format!(
                    "https://logs.example.net/tenant-{g:03}-{tag:08x}/shard-{g:03}-{:08x}/entry-{lane:02}-{:04}.log",
                    tag.rotate_left(13),
                    (i * 17) % 1000
                )
                .into_bytes(),
            );
        }
    }
    let d16_sym_refs: Vec<&[u8]> = d16_sym_storage.iter().map(Vec::as_slice).collect();
    let d16_sym_buf = FrseCodec::with_config(no_wd)
        .encode_with(EncodeInput::slices(&d16_sym_refs).with_validity(&d16_sym_val))
        .unwrap();
    assert_eq!(d16_sym_buf.as_page().anchor_mode(), AnchorMode::Delta16);
    assert_eq!(d16_sym_buf.as_page().residual_mode(), ResidualMode::Symbol);
    for (name, r) in [
        ("d16_sym_single", 7..8),
        ("d16_sym_short_unaligned", 3..19),
        ("d16_sym_mid_multi_tile", 17..2105),
        ("d16_sym_aligned_multi_tile", 16..2048),
        ("d16_sym_full", 0..2300),
    ] {
        assert_range_views_parity(name, d16_sym_buf.as_page(), r, 5, false);
    }

    // 2. Multi-tile (> 2048 rows) Delta16 + Radix with exceptions across unaligned ranges.
    let mut rad_rng = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut d16_rad_storage: Vec<String> = (0..2200usize)
        .map(|i| {
            let bucket = i / 8;
            let len = 32 + (i % 5);
            let hex = make_lcg_hex(&mut rad_rng, len);
            let hex_s = std::str::from_utf8(&hex).unwrap();
            if i == 33 || i == 1111 {
                format!("aaaa{bucket:03x}bbbb{bucket:04x}ccccZ{}", &hex_s[..len - 1])
            } else {
                format!("aaaa{bucket:03x}bbbb{bucket:04x}cccc{hex_s}")
            }
        })
        .collect();
    d16_rad_storage.sort();
    let d16_rad_refs: Vec<&[u8]> = d16_rad_storage.iter().map(String::as_bytes).collect();
    let d16_rad_buf = FrseCodec::with_config(no_wd).encode(&d16_rad_refs).unwrap();
    assert_eq!(d16_rad_buf.as_page().anchor_mode(), AnchorMode::Delta16);
    assert_eq!(
        d16_rad_buf.as_page().residual_mode(),
        ResidualMode::Nibble16
    );
    for (name, r) in [
        ("d16_rad_short", 5..21),
        ("d16_rad_unaligned_multi", 19..2150),
        ("d16_rad_full", 0..2200),
    ] {
        assert_range_views_parity(name, d16_rad_buf.as_page(), r, 6, false);
    }

    // 3. Bimodal wide-blob (> 16 KiB single row) + short rows on Direct + Symbol.
    let big_blob = "repeating-pattern-for-symbol-compression/".repeat(600);
    assert!(big_blob.len() > 16 * 1024);
    let mut bimodal_storage: Vec<Vec<u8>> = (0..256usize)
        .map(|i| {
            if i == 77 {
                big_blob.as_bytes().to_vec()
            } else {
                format!("row-{i:04}-repeating-pattern").into_bytes()
            }
        })
        .collect();
    bimodal_storage.push(b"tiny".to_vec());
    let bimodal_refs: Vec<&[u8]> = bimodal_storage.iter().map(Vec::as_slice).collect();
    let bimodal_buf = FrseCodec::with_config(no_wd).encode(&bimodal_refs).unwrap();
    assert_range_views_parity("bimodal_full", bimodal_buf.as_page(), 0..257, 9, false);
    assert_range_views_parity("bimodal_sub", bimodal_buf.as_page(), 50..150, 9, false);

    // 4. O(1) inline-only constant-length (<= 12 B) pages must skip allocating `output` entirely.
    let mut rng = 0xCAFE_BABE_1357_2468u64;
    let hex8_storage: Vec<Vec<u8>> = (0..1500).map(|_| make_lcg_hex(&mut rng, 8)).collect();
    let hex8_refs: Vec<&[u8]> = hex8_storage.iter().map(Vec::as_slice).collect();
    let hex8_buf = FrseCodec::with_config(no_wd).encode(&hex8_refs).unwrap();
    assert_range_views_parity("inline_o1_radix_full", hex8_buf.as_page(), 0..1500, 0, true);
    assert_range_views_parity("inline_o1_radix_sub", hex8_buf.as_page(), 17..1400, 3, true);

    // Constant 12-byte high-entropy raw rows -> Direct + Raw zero-copy inline path.
    let raw12_storage: Vec<Vec<u8>> = (0..1500)
        .map(|_| {
            (0..12)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    u8::try_from((rng >> 56) & 0xFF).unwrap()
                })
                .collect()
        })
        .collect();
    let raw12_refs: Vec<&[u8]> = raw12_storage.iter().map(Vec::as_slice).collect();
    let raw12_buf = FrseCodec::with_config(no_wd).encode(&raw12_refs).unwrap();
    assert_eq!(raw12_buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(raw12_buf.as_page().residual_mode(), ResidualMode::Raw);
    assert_range_views_parity("inline_o1_raw_full", raw12_buf.as_page(), 0..1500, 0, true);
    assert_range_views_parity(
        "inline_o1_raw_tail",
        raw12_buf.as_page(),
        1498..1500,
        0,
        true,
    );

    // Constant 6-byte WholeDictionary codes -> O(1) inline-only scratch path.
    let codes: [&[u8]; 6] = [
        b"CODE01", b"CODE02", b"CODE03", b"CODE04", b"CODE05", b"CODE06",
    ];
    let wd_const_rows: Vec<&[u8]> = (0..1500).map(|i| codes[i % codes.len()]).collect();
    let wd_const_buf = FrseCodec::default().encode(&wd_const_rows).unwrap();
    assert_eq!(
        wd_const_buf.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert_range_views_parity(
        "inline_o1_wd_full",
        wd_const_buf.as_page(),
        0..1500,
        0,
        true,
    );
}
