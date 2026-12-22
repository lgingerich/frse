#![no_main]

//! Structure-aware wire-mutation fuzzer: encodes a valid FRSE page covering all PR #15 modes and
//! flags (`FLAG_CONSTANT`, `FLAG_FOLDED_VALIDITY`, `FLAG_LEX_SORTED_SYMS`, `SHARED_POOL_FLAG`,
//! 4-quarter `tok_index`, `WholeDictionary` flat & recursive, `Radix` + PFOR, `RowLz`, `Symbol`
//! U8/U12/LongPrefix), applies fuzzer-driven mutations to the wire bytes, and verifies that
//! `FrsePage::open` and every downstream `frse` / `frse-arrow` operation never panic, OOM, or UB.

use std::ops::Bound;

use frse::{CodecConfig, DecodeOptions, EncodeInput, FrseCodec, FrsePage};
use frse_arrow::FrsePageArrowExt;
use libfuzzer_sys::arbitrary::Unstructured;
use libfuzzer_sys::fuzz_target;

fn build_seed_wire(template: u8, checksum: bool, whole_dict: bool) -> Vec<u8> {
    let mut cfg = CodecConfig::default()
        .with_checksum(checksum)
        .with_whole_dictionary(whole_dict);
    let mut validity: Option<Vec<u8>> = None;
    let owned: Vec<Vec<u8>> = match template % 10 {
        // 0: FLAG_CONSTANT without NULLs
        0 => vec![b"constant_payload_over_12_bytes".to_vec(); 70],
        // 1: FLAG_CONSTANT with sparse NULLs (FLAG_FOLDED_VALIDITY)
        1 => {
            let mut bm = vec![0xFFu8; 70usize.div_ceil(8)];
            bm[0] &= !0b0000_0001;
            bm[4] &= !0b0001_0000;
            validity = Some(bm);
            vec![b"const_with_nulls_12345".to_vec(); 70]
        }
        // 2: WholeDictionary flat (< 512B) with NULLs
        2 => {
            let pool = [b"alpha".as_slice(), b"beta_1234567890", b"gamma_long_val"];
            let mut bm = vec![0xFFu8; 96 / 8];
            bm[0] &= !0b0000_0100;
            validity = Some(bm);
            (0..96).map(|i| pool[i % pool.len()].to_vec()).collect()
        }
        // 3: WholeDictionary recursive Delta16 + Symbol
        3 => (0..130)
            .map(|i| {
                format!(
                    "https://storage.example.org/warehouse/tenant-{:02}/part_{:03}.parquet",
                    (i % 24) / 4,
                    i % 24
                )
                .into_bytes()
            })
            .collect(),
        // 4: Direct + Symbol + 4-quarter tok_index + FLAG_LEX_SORTED_SYMS + SHARED_POOL_FLAG
        4 => {
            cfg = cfg.with_whole_dictionary(false);
            let mut bm = vec![0xFFu8; 130usize.div_ceil(8)];
            bm[8] &= !0b0000_0010; // sparse NULL -> FLAG_FOLDED_VALIDITY
            validity = Some(bm);
            (0..130)
                .map(|i| {
                    format!(
                        "svc=gateway region=us-east-{} path=/v1/users/{:04}/profile?ok={}",
                        i % 4,
                        i * 17,
                        i % 2
                    )
                    .into_bytes()
                })
                .collect()
        }
        // 5: Delta16 + Symbol (sorted structured URLs)
        5 => {
            cfg = cfg.with_whole_dictionary(false);
            let mut rows: Vec<Vec<u8>> = (0..130u32)
                .map(|i| {
                    format!(
                        "https://api.example.com/v2/org/{:03}/repo/{:04}/commit/{:08x}",
                        i / 10,
                        i,
                        i.wrapping_mul(2_654_435_761u32)
                    )
                    .into_bytes()
                })
                .collect();
            rows.sort();
            rows
        }
        // 6: SkeletonNibble16 + PFOR exceptions
        6 => (0..70u32)
            .map(|i| {
                if i == 5 {
                    b"EXCEPTION!".to_vec()
                } else {
                    format!(
                        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
                        i * 7919,
                        i & 0xFFFF,
                        i & 0xFFF,
                        (i * 3) & 0xFFF,
                        u64::from(i) * 1_000_003
                    )
                    .into_bytes()
                }
            })
            .collect(),
        // 7: Radix64 + PFOR exception
        7 => {
            const B64: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
            (0..70usize)
                .map(|i| {
                    if i == 9 {
                        b"<!dirty!>".to_vec()
                    } else {
                        (0..28)
                            .map(|j| B64[(i * 31 + j * 17) & 63])
                            .collect()
                    }
                })
                .collect()
        }
        // 8: RowLz (long repetitive JSON blobs)
        8 => {
            cfg = cfg.with_whole_dictionary(false);
            (0..16usize)
                .map(|i| {
                    format!(
                        "{{\"event_id\":\"evt_{i:06}\",\"service\":\"checkout-api\",\"region\":\"us-east-1\",\
                         \"payload\":{{\"user\":\"user_{i:04}\",\"items\":[\"sku_001\",\"sku_002\",\"sku_003\"],\
                         \"metadata\":\"repeated_json_segment_repeated_json_segment_{i:04}\"}}}}"
                    )
                    .into_bytes()
                })
                .collect()
        }
        // 9: Direct + Raw (tiny / incompressible) with NULLs
        _ => {
            cfg = cfg.with_whole_dictionary(false);
            let mut bm = vec![0xFFu8; 16 / 8];
            bm[0] = 0b1010_1101;
            validity = Some(bm);
            (0..16u8)
                .map(|i| vec![i, i.wrapping_mul(37), 0xFF, 0x00, i ^ 0xA5])
                .collect()
        }
    };
    let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let mut input = EncodeInput::slices(&refs);
    if let Some(ref bm) = validity {
        input = input.with_validity(bm);
    }
    FrseCodec::with_config(cfg)
        .encode_with(input)
        .expect("seed column must encode")
        .into_inner()
}

fuzz_target!(|data: &[u8]| {
    let mut u = Unstructured::new(data);
    let Ok(template) = u.arbitrary::<u8>() else {
        return;
    };
    let Ok(checksum) = u.arbitrary::<bool>() else {
        return;
    };
    let Ok(whole_dict) = u.arbitrary::<bool>() else {
        return;
    };
    let mut wire = build_seed_wire(template, checksum, whole_dict);
    if wire.is_empty() {
        return;
    }

    // Apply 1..=8 fuzzer-driven mutations to the valid wire buffer.
    let num_mutations = u.int_in_range(1usize..=8).unwrap_or(1);
    for _ in 0..num_mutations {
        let op = u.int_in_range(0u8..=5).unwrap_or(0);
        if wire.is_empty() {
            break;
        }
        let pos = u.int_in_range(0usize..=wire.len() - 1).unwrap_or(0);
        match op {
            // Flip bits at pos
            0 => {
                let mask = u.arbitrary::<u8>().unwrap_or(1);
                wire[pos] ^= mask;
            }
            // Overwrite byte at pos
            1 => {
                wire[pos] = u.arbitrary::<u8>().unwrap_or(0);
            }
            // Overwrite u32 at pos (hits header row_count/total_raw_bytes/section_lens/offsets)
            2 => {
                if pos + 4 <= wire.len() {
                    let val = u.arbitrary::<u32>().unwrap_or(0);
                    wire[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            // Truncate at pos
            3 => {
                wire.truncate(pos);
            }
            // Insert 1..=8 bytes at pos
            4 => {
                let n = u.int_in_range(1usize..=8).unwrap_or(1);
                let byte = u.arbitrary::<u8>().unwrap_or(0);
                for _ in 0..n {
                    wire.insert(pos, byte);
                }
            }
            // Delete 1..=8 bytes at pos
            _ => {
                let n = u.int_in_range(1usize..=8).unwrap_or(1).min(wire.len() - pos);
                wire.drain(pos..pos + n);
            }
        }
    }

    let Ok(page) = FrsePage::open(&wire, &DecodeOptions::default()) else {
        return;
    };
    let num_rows = page.row_count();
    let total_raw = page.total_raw_bytes();
    if num_rows > 4096 || total_raw > 1_048_576 {
        return;
    }

    let mut out = Vec::new();
    let mut offs = Vec::new();
    let mut vdata = Vec::new();
    let mut views = Vec::new();
    page.decode().all(&mut out, &mut offs);
    let _ = page.decode().all_views(0, &mut vdata, &mut views);

    let pinned = page
        .into_pinned()
        .expect("validated page must open into_pinned");
    pinned.all(&mut out, &mut offs);
    let _ = pinned.all_views(0, &mut vdata, &mut views);

    let end = num_rows.min(64);
    let _ = page.decode().range(0..end, &mut out, &mut offs);
    let _ = page.decode().range_views(0..end, 0, &mut vdata, &mut views);
    let _ = pinned.range(0..end, &mut out, &mut offs);
    let _ = pinned.range_views(0..end, 0, &mut vdata, &mut views);

    let words = (num_rows as usize).div_ceil(64);
    let sel_mask = vec![0xAAAA_5555_AAAA_5555u64; words];
    let _ = page.decode().mask(&sel_mask, &mut out, &mut offs);
    let _ = page.decode().mask_views(&sel_mask, 0, &mut vdata, &mut views);

    let mut bm = Vec::new();
    page.filter().eq(b"a", &mut bm).unwrap();
    page.filter().starts_with(b"https", &mut bm).unwrap();
    page.filter().ends_with(b"0", &mut bm).unwrap();
    page.filter().contains(b"e", &mut bm).unwrap();
    page.filter().like(b"%a_%", &mut bm).unwrap();
    page.filter().ignore_ascii_case().like(b"%A_%", &mut bm).unwrap();
    page.filter()
        .between(Bound::Included(b"a".as_slice()), Bound::Excluded(b"z".as_slice()), &mut bm)
        .unwrap();
    page.filter().is_null(&mut bm).unwrap();
    page.filter().is_not_null(&mut bm).unwrap();

    let _ = page.compute_min_max();
    let _ = page.to_binary_array();
    let _ = page.to_binary_view_array();
    let _ = page.to_string_array();
    let _ = page.to_string_view_array();
    let _ = page.to_dictionary_string_array();
});
