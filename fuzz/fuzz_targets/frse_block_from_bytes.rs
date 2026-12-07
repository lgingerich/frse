#![no_main]

use std::ops::Bound;

use frse::{
    CodecError, DecodeLimits, FrseBlock, InSet, ReadOptions, SeedDictionary, verify_block_checksum,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // 1. Raw FRSE block deserialization (untrusted canonical validation) & checksum scan.
    let checksum_result = verify_block_checksum(data);
    if let Ok(block) = FrseBlock::from_bytes(data, &ReadOptions::default()) {
        assert_eq!(
            checksum_result.expect("accepted block must pass verify_block_checksum"),
            block.has_checksum()
        );
        let num_rows = block.row_count();
        if num_rows > 0 {
            let tight_rows = DecodeLimits::new().with_rows_max(num_rows - 1);
            let err = FrseBlock::from_bytes(data, &ReadOptions::new().with_limits(tight_rows))
                .expect_err("rows_max below row_count must reject");
            assert!(matches!(err, CodecError::LimitExceeded { .. }));
        }
        let total_raw_bytes = block.total_raw_bytes();
        if total_raw_bytes > 0 {
            let tight_bytes = DecodeLimits::new().with_decoded_bytes_max(total_raw_bytes - 1);
            let err = FrseBlock::from_bytes(data, &ReadOptions::new().with_limits(tight_bytes))
                .expect_err("decoded_bytes_max below total_raw_bytes must reject");
            assert!(matches!(err, CodecError::LimitExceeded { .. }));
        }
        let _ = block.compressed_bytes();
        let _ = block.null_count();
        let _ = block.prune().value_min();
        let _ = block.prune().value_max();
        let _ = block.prune().might_contain(b"test");
        let _ = block.prune().might_contain_range(
            Bound::Included(b"a".as_slice()),
            Bound::Excluded(b"z".as_slice()),
        );
        let _ = block.prune().might_contain_prefix(b"a");
        let _ = block.prune().might_contain_substring(b"a");

        // Exercise bounded decode, late materialization, export & query operations on accepted
        // blocks.
        if num_rows <= 4096 {
            let mut decoded_data = Vec::new();
            let mut decoded_offsets = Vec::new();
            block.decode().all(&mut decoded_data, &mut decoded_offsets);
            if let Some(export) = block.as_whole_dictionary() {
                let mut ids = vec![0u32; num_rows as usize];
                export
                    .unpack_ids(&mut ids)
                    .expect("ids holds num_rows entries");
            }
            let _ =
                block.decode().range(0..num_rows.min(64), &mut decoded_data, &mut decoded_offsets);
            let sample_indices: Vec<u32> = [0, num_rows / 2, num_rows.saturating_sub(1)]
                .into_iter()
                .filter(|&row_idx| row_idx < num_rows)
                .collect();
            let _ = block.decode().indices(&sample_indices, &mut decoded_data, &mut decoded_offsets);
            let mut scratch = vec![0u8; 256];
            for &row_idx in &sample_indices {
                let _ = block.decode().row_into(row_idx, &mut scratch);
                let _ = block.rows().hash(row_idx);
                let _ = block.rows().byte_len(row_idx);
                let _ = block.rows().row_eq(0, row_idx);
                let _ = block.rows().compare(0, row_idx);
            }
            // Ids at and past the end, and a too-small buffer, must be rejected without panicking.
            for row_idx in [num_rows, num_rows + 1, num_rows.div_ceil(64) * 64, u32::MAX] {
                assert!(block.rows().byte_len(row_idx).is_err());
                assert!(block.is_valid(row_idx).is_err());
                assert!(block.rows().eq(row_idx, b"a").is_err());
                assert!(block.rows().contains(row_idx, b"a").is_err());
                assert!(block.rows().hash(row_idx).is_err());
                assert!(block.rows().row_eq(0, row_idx).is_err());
                assert!(block.decode().row(row_idx, &mut decoded_data).is_err());
                assert!(block.decode().row_into(row_idx, &mut scratch).is_err());
            }
            if num_rows > 0 {
                let _ = block.decode().row_into(0, &mut []);
            }
            let mut bitmap = Vec::new();
            block
                .filter().eq(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ne(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().lt(b"m", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().le(b"m", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().gt(b"m", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ge(b"m", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().between(Bound::Included(b"a".as_slice()), Bound::Included(b"z".as_slice()), &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().in_values(&[b"a", b"b"], &mut bitmap)
                .expect("no selection mask to reject");
            let in_set = InSet::new(&[b"a", b"b"]);
            block
                .filter().in_set(&in_set, &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().starts_with(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().contains(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ends_with(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ignore_ascii_case().eq(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ignore_ascii_case().starts_with(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ignore_ascii_case().ends_with(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().ignore_ascii_case().contains(b"a", &mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().is_null(&mut bitmap)
                .expect("no selection mask to reject");
            block
                .filter().is_not_null(&mut bitmap)
                .expect("no selection mask to reject");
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
