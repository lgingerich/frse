#![no_main]

use frse::{FrseBlock, FrseBlockRef, ReadOptions};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Both lazy open paths skip the per-row canonical scan, so nothing they expose, including
    // materialization, may panic on any malformed wire.
    let options = ReadOptions::default();
    for loaded in [
        FrseBlockRef::from_bytes_checksummed(data, &options),
        FrseBlockRef::from_bytes_trusted(data, &options),
    ] {
        let Ok(block_ref) = loaded else { continue };
        let _ = block_ref.might_contain(b"probe");
        let _ = block_ref.might_contain_prefix(b"a");
        let _ = block_ref.might_contain_substring(b"a");
        let _ = block_ref.has_checksum();
        let _ = block_ref.has_nulls();
        let _ = block_ref.total_raw_bytes();
        if block_ref.row_count() > 0 {
            let mut scratch = [0u8; 128];
            let _ = block_ref.byte_len(0);
            let _ = block_ref.decode_row_exact(0, &mut scratch);
            let _ = block_ref.is_valid(0);
        }
        // Metadata read from the borrowed slice agrees with the fully validated block.
        if let Ok(owned) = FrseBlock::from_bytes(data, &options) {
            assert_eq!(block_ref.row_count(), owned.row_count());
            assert_eq!(block_ref.null_count(), owned.null_count());
        }
        let _ = block_ref.as_block();
    }
});
