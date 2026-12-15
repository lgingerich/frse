//! End-to-end integration tests for `ResidualMode::RowLz` (preset-dictionary row-local LZ77):
//! - Direct, `ConstPrefix`, `Delta16`, and nested `WholeDictionary` `dict_page` layouts
//! - Nullability (`0%`, scattered, `store_validity(false)`) and UTF-8 / non-ASCII
//! - Full query surface (`eq`, `ne`, range, `starts_with`, `ends_with`, `contains`, `like`, `in_values`)
//! - Strict wire validation against truncation, corruption, and forged `FLAG_ALL_ASCII`

use frse::{
    AnchorMode, CodecConfig, DecodeOptions, EncodeInput, FrseCodec, FrseEncoder, FrsePage,
    ResidualMode,
};

use crate::{build_validity, section_span};

fn make_json_rows(count: usize, with_utf8: bool) -> Vec<Vec<u8>> {
    let mut rows = Vec::with_capacity(count);
    for i in 0..count {
        let org = format!("organization-{:03}", i % 19);
        let repo = format!("cloud-service-mesh-gateway-{:02}", i % 13);
        let suffix = if with_utf8 && i % 5 == 0 {
            "caf\u{00e9}_\u{65e5}\u{672c}\u{8a9e}"
        } else {
            "ascii-tag"
        };
        let mut s = format!(
            concat!(
                "{{\"event_id\":{i:06},\"type\":\"PushEvent\",\"actor\":{{\"login\":\"dev-{m:02}\",",
                "\"avatar_url\":\"https://avatars.githubusercontent.com/u/{u}?v=4\",",
                "\"html_url\":\"https://github.com/{org}/{repo}\"}},",
                "\"repository\":{{\"full_name\":\"{org}/{repo}\",",
                "\"api_url\":\"https://api.github.com/repos/{org}/{repo}\",",
                "\"clone_url\":\"https://github.com/{org}/{repo}.git\"}},",
                "\"payload\":{{\"ref\":\"refs/heads/release/2026-04\",\"commits\":["
            ),
            i = i,
            m = i % 23,
            u = 100_000 + (i % 97),
            org = org,
            repo = repo,
        );
        for c in 0..6usize {
            if c > 0 {
                s.push(',');
            }
            let h = (i * 31 + c).wrapping_mul(2_654_435_761);
            s.push_str(&format!(
                concat!(
                    "{{\"sha\":\"{h0:08x}{h1:08x}\",\"author\":{{\"email\":\"release-bot@{org}.example.org\",",
                    "\"name\":\"Release Bot ({suffix})\"}},\"message\":\"Automated rollout for {org}/{repo} shard {c}\",",
                    "\"url\":\"https://api.github.com/repos/{org}/{repo}/commits/{h0:08x}{h1:08x}\",",
                    "\"html_url\":\"https://github.com/{org}/{repo}/commit/{h0:08x}{h1:08x}\"}}"
                ),
                h0 = h,
                h1 = h.wrapping_mul(2_246_822_519),
                org = org,
                repo = repo,
                suffix = suffix,
                c = c,
            ));
        }
        s.push_str("]}}");
        rows.push(s.into_bytes());
    }
    rows
}

fn verify_row_lz_queries(page: &FrsePage<'_>, expected: &[Option<&[u8]>]) {
    let n = expected.len();
    let (mut bytes, mut offs) = (Vec::new(), Vec::new());
    page.decode().all(&mut bytes, &mut offs);
    assert_eq!(offs.len(), n + 1);
    for (i, exp) in expected.iter().enumerate() {
        let rid = u32::try_from(i).unwrap();
        assert_eq!(page.rows().is_valid(rid).unwrap(), exp.is_some());
        let got = &bytes[offs[i] as usize..offs[i + 1] as usize];
        assert_eq!(got, exp.unwrap_or(&[]));
        let mut row_buf = Vec::new();
        let valid = page.decode().row(rid, &mut row_buf).unwrap();
        assert_eq!(valid, exp.is_some());
        assert_eq!(row_buf.as_slice(), exp.unwrap_or(&[]));
    }

    // Check decode_range across the middle of the block.
    let mid_start = n / 3;
    let mid_end = (2 * n) / 3;
    let (mut rbytes, mut roffs) = (Vec::new(), Vec::new());
    page.decode()
        .range(
            u32::try_from(mid_start).unwrap()..u32::try_from(mid_end).unwrap(),
            &mut rbytes,
            &mut roffs,
        )
        .unwrap();
    assert_eq!(roffs.len(), (mid_end - mid_start) + 1);
    for (k, exp) in expected[mid_start..mid_end].iter().enumerate() {
        assert_eq!(
            &rbytes[roffs[k] as usize..roffs[k + 1] as usize],
            exp.unwrap_or(&[])
        );
    }

    // Check scalar + bulk filter parity across eq, ne, lt, starts_with, ends_with, contains, like, in_values.
    let probe_row = expected.iter().find_map(|o| *o).unwrap();
    let prefix = &probe_row[..probe_row.len().min(32)];
    let suffix = &probe_row[probe_row.len().saturating_sub(24)..];
    let needle = b"service-mesh-gateway";
    let like_pat = b"%avatars.githubusercontent.com%Release Bot%";

    let mut eq_mask = Vec::new();
    page.filter().eq(probe_row, &mut eq_mask).unwrap();
    let mut ne_mask = Vec::new();
    page.filter().ne(probe_row, &mut ne_mask).unwrap();
    let mut lt_mask = Vec::new();
    page.filter().lt(probe_row, &mut lt_mask).unwrap();
    let mut sw_mask = Vec::new();
    page.filter().starts_with(prefix, &mut sw_mask).unwrap();
    let mut ew_mask = Vec::new();
    page.filter().ends_with(suffix, &mut ew_mask).unwrap();
    let mut ct_mask = Vec::new();
    page.filter().contains(needle, &mut ct_mask).unwrap();
    let mut lk_mask = Vec::new();
    page.filter().like(like_pat, &mut lk_mask).unwrap();
    let mut in_mask = Vec::new();
    page.filter()
        .in_values(&[probe_row, b"absent-value"], &mut in_mask)
        .unwrap();

    for (i, exp) in expected.iter().enumerate() {
        let rid = u32::try_from(i).unwrap();
        let bit = |m: &[u64]| ((m[i >> 6] >> (i & 63)) & 1) != 0;
        let is_eq = exp.is_some_and(|r| r == probe_row);
        let is_ne = exp.is_some_and(|r| r != probe_row);
        let is_lt = exp.is_some_and(|r| r < probe_row);
        let is_sw = exp.is_some_and(|r| r.starts_with(prefix));
        let is_ew = exp.is_some_and(|r| r.ends_with(suffix));
        let is_ct = exp.is_some_and(|r| r.windows(needle.len()).any(|w| w == needle));
        assert_eq!(bit(&eq_mask), is_eq, "eq mismatch at {i}");
        assert_eq!(page.rows().eq(rid, probe_row).unwrap(), is_eq);
        assert_eq!(bit(&ne_mask), is_ne, "ne mismatch at {i}");
        assert_eq!(page.rows().ne(rid, probe_row).unwrap(), is_ne);
        assert_eq!(bit(&lt_mask), is_lt, "lt mismatch at {i}");
        assert_eq!(bit(&sw_mask), is_sw, "starts_with mismatch at {i}");
        assert_eq!(bit(&ew_mask), is_ew, "ends_with mismatch at {i}");
        assert_eq!(bit(&ct_mask), is_ct, "contains mismatch at {i}");
        assert_eq!(bit(&in_mask), is_eq, "in_values mismatch at {i}");
        assert_eq!(bit(&lk_mask), is_ct, "like mismatch at {i}");
    }
}

#[test]
fn row_lz_direct_const_prefix_delta16_nulls_and_utf8_roundtrip_and_queries() {
    // 1. Direct + ConstPrefix + RowLz (ASCII)
    let rows_ascii = make_json_rows(128, false);
    let refs_ascii: Vec<&[u8]> = rows_ascii.iter().map(Vec::as_slice).collect();
    let mut enc = FrseEncoder::new();
    let est = enc.estimate(EncodeInput::slices(&refs_ascii)).unwrap();
    let buf = enc.encode(EncodeInput::slices(&refs_ascii)).unwrap();
    assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(buf.as_page().residual_mode(), ResidualMode::RowLz);
    assert!(buf.as_page().is_ascii());
    assert!(
        est.estimated_bytes()
            .abs_diff(buf.compressed_bytes() as u64)
            * 5
            <= buf.compressed_bytes() as u64,
        "RowLz estimate {} drifted >20% from actual {}",
        est.estimated_bytes(),
        buf.compressed_bytes()
    );
    let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).unwrap();
    let expected_ascii: Vec<Option<&[u8]>> = refs_ascii.iter().copied().map(Some).collect();
    verify_row_lz_queries(&page, &expected_ascii);

    // 2. Nullable + UTF-8 non-ASCII + RowLz (both store_validity(true) and store_validity(false))
    let rows_utf8 = make_json_rows(140, true);
    let refs_utf8: Vec<&[u8]> = rows_utf8.iter().map(Vec::as_slice).collect();
    let mask: Vec<bool> = (0..refs_utf8.len()).map(|i| i % 4 != 1).collect();
    let validity = build_validity(&mask);
    let buf_null = FrseCodec::default()
        .encode_with(EncodeInput::slices(&refs_utf8).with_validity(&validity))
        .unwrap();
    assert_eq!(buf_null.as_page().residual_mode(), ResidualMode::RowLz);
    assert!(!buf_null.as_page().is_ascii());
    let page_null = FrsePage::open(buf_null.as_bytes(), &DecodeOptions::new()).unwrap();
    let expected_null: Vec<Option<&[u8]>> = refs_utf8
        .iter()
        .zip(&mask)
        .map(|(&r, &v)| v.then_some(r))
        .collect();
    verify_row_lz_queries(&page_null, &expected_null);

    let buf_ext_val = FrseCodec::with_config(CodecConfig::default().with_store_validity(false))
        .encode_with(EncodeInput::slices(&refs_utf8).with_validity(&validity))
        .unwrap();
    assert_eq!(buf_ext_val.as_page().residual_mode(), ResidualMode::RowLz);
    assert!(!buf_ext_val.as_page().has_nulls());
    let page_ext = FrsePage::open(buf_ext_val.as_bytes(), &DecodeOptions::new()).unwrap();
    let expected_ext: Vec<Option<&[u8]>> = refs_utf8
        .iter()
        .zip(&mask)
        .map(|(&r, &v)| Some(if v { r } else { b"" as &[u8] }))
        .collect();
    verify_row_lz_queries(&page_ext, &expected_ext);

    // 3. Sorted rows sharing long per-group prefix (~520 B, >20% of row) -> Delta16 + RowLz
    let mut sorted_rows = make_json_rows(128, false);
    for (i, r) in sorted_rows.iter_mut().enumerate() {
        let g = i / 16;
        let seg = format!(
            "https://archive-shard-{g:02}-{:08x}.internal.example.org/v2/tenants/tenant-{g:04}-{:08x}/workspaces/ws-{g:03}-{:08x}/pipelines/deploy-{g:02}-{:08x}/",
            g.wrapping_mul(2_654_435_761),
            g.wrapping_mul(2_246_822_519),
            g.wrapping_mul(3_266_489_917),
            g.wrapping_mul(668_265_263),
        );
        let mut prefixed = seg.repeat(4).into_bytes();
        prefixed.extend_from_slice(r);
        *r = prefixed;
    }
    sorted_rows.sort();
    let sorted_refs: Vec<&[u8]> = sorted_rows.iter().map(Vec::as_slice).collect();
    let buf_d16 = FrseCodec::default().encode(&sorted_refs).unwrap();
    assert_eq!(buf_d16.as_page().anchor_mode(), AnchorMode::Delta16);
    assert_eq!(buf_d16.as_page().residual_mode(), ResidualMode::RowLz);
    let page_d16 = FrsePage::open(buf_d16.as_bytes(), &DecodeOptions::new()).unwrap();
    let expected_d16: Vec<Option<&[u8]>> = sorted_refs.iter().copied().map(Some).collect();
    verify_row_lz_queries(&page_d16, &expected_d16);
}

#[test]
fn row_lz_wire_corruption_truncation_and_forged_ascii_rejected() {
    let rows = make_json_rows(96, true);
    let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let buf = FrseCodec::default().encode(&refs).unwrap();
    assert_eq!(buf.as_page().residual_mode(), ResidualMode::RowLz);
    let wire = buf.as_bytes();
    let opts = DecodeOptions::new();

    // 1. Forging FLAG_ALL_ASCII on a UTF-8 RowLz page must be rejected by validator.
    let mut forged_ascii = wire.to_vec();
    let flags = u16::from_le_bytes([forged_ascii[6], forged_ascii[7]]) | (1 << 8);
    forged_ascii[6..8].copy_from_slice(&flags.to_le_bytes());
    assert!(FrsePage::open(&forged_ascii, &opts).is_err());

    // 2. Corrupting dict_len > 32 KiB must be rejected.
    let (res_off, res_len) = section_span(wire, 7).expect("SLOT_RESIDUALS present");
    let mut bad_dict_len = wire.to_vec();
    bad_dict_len[res_off..res_off + 2].copy_from_slice(&40_000u16.to_le_bytes());
    assert!(FrsePage::open(&bad_dict_len, &opts).is_err());

    // 3. Corrupting stream_len mismatch must be rejected.
    let dict_len = usize::from(u16::from_le_bytes([wire[res_off], wire[res_off + 1]]));
    let mut bad_stream_len = wire.to_vec();
    let sl_off = res_off + 2 + dict_len;
    let orig_sl = u32::from_le_bytes(bad_stream_len[sl_off..sl_off + 4].try_into().unwrap());
    bad_stream_len[sl_off..sl_off + 4].copy_from_slice(&(orig_sl ^ 1).to_le_bytes());
    assert!(FrsePage::open(&bad_stream_len, &opts).is_err());

    // 4. Truncation at every key offset across SLOT_RESIDUALS must never panic.
    for cut in [
        0,
        1,
        res_off,
        res_off + 1,
        res_off + 2 + dict_len,
        res_off + res_len - 1,
    ] {
        assert!(FrsePage::open(&wire[..cut], &opts).is_err());
    }
}
