#![no_main]

use frse::{FrseBlock, FrseBlockRef, ReadOptions, SeedDictionary};
use libfuzzer_sys::fuzz_target;

fn exercise_block_ref(data: &[u8], options: &ReadOptions<'_>) {
    // Both lazy open paths skip the per-row canonical scan, so nothing they expose, including
    // materialization, may panic on any malformed wire.
    for loaded in [
        FrseBlockRef::from_bytes_checksummed(data, options),
        FrseBlockRef::from_bytes_trusted(data, options),
    ] {
        let Ok(block_ref) = loaded else { continue };
        let row_count = block_ref.row_count();
        let _ = block_ref.might_contain(b"probe");
        let _ = block_ref.might_contain_prefix(b"a");
        let _ = block_ref.might_contain_substring(b"a");
        let _ = block_ref.has_checksum();
        let _ = block_ref.has_nulls();
        let _ = block_ref.valid_count();
        let _ = block_ref.is_materialized();
        let _ = block_ref.verify_checksum();
        let _ = block_ref.total_raw_bytes();
        let _ = block_ref.decoded_buffer_len();
        let mut scratch = [0u8; 128];
        if row_count > 0 {
            let _ = block_ref.byte_len(0);
            let _ = block_ref.decode_row_exact(0, &mut scratch);
            let _ = block_ref.is_valid(0);
            let _ = block_ref.is_null(0);
        }
        for bad_row in [row_count, u32::MAX] {
            assert!(block_ref.is_valid(bad_row).is_err());
            assert!(block_ref.is_null(bad_row).is_err());
            assert!(block_ref.byte_len(bad_row).is_err());
            assert!(block_ref.decode_row_exact(bad_row, &mut scratch).is_err());
        }
        // Metadata read from the borrowed slice agrees with the fully validated block.
        if let Ok(owned) = FrseBlock::from_bytes(data, options) {
            assert_eq!(row_count, owned.row_count());
            assert_eq!(block_ref.null_count(), owned.null_count());
        }
        let _ = block_ref.as_block();
        let _ = block_ref.to_owned_block();
    }
}

fuzz_target!(|data: &[u8]| {
    exercise_block_ref(data, &ReadOptions::default());

    // Split arbitrary input into (seed_bytes, block_bytes) to fuzz external-seed lazy open.
    if data.len() > 2 {
        let split = (usize::from(data[0]) << 8 | usize::from(data[1])) % data.len();
        let seed_end = 2 + split.min(data.len() - 2);
        if let Ok(seed) = SeedDictionary::from_bytes(&data[2..seed_end]) {
            exercise_block_ref(&data[seed_end..], &ReadOptions::new().with_seed(&seed));
        }
    }
});
