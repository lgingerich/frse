#![no_main]

use frse::{ReadOptions, FrseBlock, SeedDictionary};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // 1. Raw FRSE block deserialization (untrusted canonical validation).
    if let Ok(block) = FrseBlock::from_bytes(data, &ReadOptions::default()) {
        let n = block.num_rows();
        let _ = block.compressed_bytes();
        let _ = block.null_count();
        let _ = block.min_value();
        let _ = block.max_value();
        let _ = block.might_contain(b"test");
        let _ = block.might_contain_range(Some((b"a", true)), Some((b"z", false)));
        let _ = block.might_contain_prefix(b"a");
        let _ = block.might_contain_substring(b"a");

        // Exercise bounded decode, late materialization, export & query operations on accepted blocks.
        if n <= 4096 {
            let mut out = Vec::new();
            let mut offs = Vec::new();
            block.decode_all(&mut out, &mut offs);
            if let Some(export) = block.as_whole_dict() {
                let mut ids = vec![0u32; n];
                export.unpack_ids(&mut ids);
            }
            let _ = block.decode_range(0..n.min(64), &mut out, &mut offs);
            let sample_idx: Vec<u32> = [0, n / 2, n.saturating_sub(1)]
                .into_iter()
                .filter(|&r| r < n)
                .map(|r| r as u32)
                .collect();
            let _ = block.decode_indices(&sample_idx, &mut out, &mut offs);
            let mut scratch = vec![0u8; 256];
            for &r_u32 in &sample_idx {
                let r = r_u32 as usize;
                let _ = block.decode_row_exact(r, &mut scratch);
                let _ = block.hash_row(r);
                let _ = block.byte_len(r);
                let _ = block.row_eq(0, r);
                let _ = block.cmp_rows(0, r);
            }
            let mut bm = Vec::new();
            block.filter_eq(b"a", None, &mut bm);
            block.filter_ne(b"a", None, &mut bm);
            block.filter_lt(b"m", None, &mut bm);
            block.filter_le(b"m", None, &mut bm);
            block.filter_gt(b"m", None, &mut bm);
            block.filter_ge(b"m", None, &mut bm);
            block.filter_between(b"a", b"z", true, true, None, &mut bm);
            block.filter_in(&[b"a", b"b"], None, &mut bm);
            block.filter_starts_with(b"a", None, &mut bm);
            block.filter_contains(b"a", None, &mut bm);
            block.filter_ends_with(b"a", None, &mut bm);
            block.filter_eq_ignore_ascii_case(b"a", None, &mut bm);
            block.filter_starts_with_ignore_ascii_case(b"a", None, &mut bm);
            block.filter_ends_with_ignore_ascii_case(b"a", None, &mut bm);
            block.filter_contains_ignore_ascii_case(b"a", None, &mut bm);
            block.filter_is_null(None, &mut bm);
            block.filter_is_not_null(None, &mut bm);
        }
    }

    // 2. Split arbitrary input into (seed_bytes, block_bytes) to fuzz external-seed path.
    if data.len() > 2 {
        let split = (usize::from(data[0]) << 8 | usize::from(data[1])) % data.len();
        let seed_end = 2 + split.min(data.len() - 2);
        if let Ok(seed) = SeedDictionary::from_bytes(&data[2..seed_end]) {
            let block_slice = &data[seed_end..];
            let _ = FrseBlock::from_bytes(block_slice, &ReadOptions::new().with_seed(&seed));
        }
    }
});
