#![no_main]

use frse::{FrseBlock, FrseBlockRef, ReadOptions};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // 1. Untrusted canonical validation via FrseBlockRef::from_bytes.
    if let Ok(block_ref) = FrseBlockRef::from_bytes(data, &ReadOptions::default()) {
        let num_rows = block_ref.row_count();
        let _ = block_ref.min_value();
        let _ = block_ref.max_value();
        let _ = block_ref.might_contain(b"probe");
        let _ = block_ref.might_contain_range(Some((b"a", true)), Some((b"z", true)));
        let _ = block_ref.might_contain_prefix(b"a");
        let _ = block_ref.has_checksum();
        let _ = block_ref.has_nulls();
        if num_rows > 0 {
            let mut scratch = [0u8; 128];
            let _ = block_ref.decode_row_exact(0, &mut scratch);
            let _ = block_ref.byte_len(0);
            let _ = block_ref.is_valid(0);
        }
        // Check parity with FrseBlock::from_bytes.
        if let Ok(owned) = FrseBlock::from_bytes(data, &ReadOptions::default()) {
            assert_eq!(block_ref.row_count(), owned.row_count());
            assert_eq!(block_ref.null_count(), owned.null_count());
            assert_eq!(block_ref.min_value(), Ok(owned.min_value()));
            assert_eq!(block_ref.max_value(), Ok(owned.max_value()));
        }
    }

    // 2. Checksummed and trusted lazy open paths (must never panic on any malformed wire).
    if let Ok(block_ref) = FrseBlockRef::from_bytes_checksummed(data, &ReadOptions::default()) {
        let _ = block_ref.min_value();
        let _ = block_ref.max_value();
        let _ = block_ref.might_contain(b"probe");
        if block_ref.row_count() > 0 {
            let mut scratch = [0u8; 128];
            let _ = block_ref.byte_len(0);
            let _ = block_ref.decode_row_exact(0, &mut scratch);
        }
    }
    if let Ok(block_ref) = FrseBlockRef::from_bytes_trusted(data, &ReadOptions::default()) {
        let _ = block_ref.might_contain(b"probe");
        if block_ref.row_count() > 0 {
            let mut scratch = [0u8; 128];
            let _ = block_ref.byte_len(0);
            let _ = block_ref.decode_row_exact(0, &mut scratch);
        }
    }
});
