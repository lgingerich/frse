//! Hardware-accelerated CRC32C (Castagnoli) checksum wrappers delegating to the [`::crc32c`]
//! crate (uses SSE4.2 / ARMv8 CRC32 instructions when available, with software fallback).

/// Compute the RFC 3720 / iSCSI CRC32C (Castagnoli) checksum of `bytes`.
#[inline]
#[must_use]
pub(crate) fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_append(0, bytes)
}

/// Extend an existing CRC32C checksum with `bytes`.
#[inline]
#[must_use]
pub(crate) fn crc32c_append(crc: u32, bytes: &[u8]) -> u32 {
    ::crc32c::crc32c_append(crc, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::narrow;

    #[test]
    fn crc32c_rfc3720_test_vectors() {
        // Standard RFC 3720 / Castagnoli check value:
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);

        // RFC 3720 Section B.4 vectors (32 bytes each):
        let zeros = [0u8; 32];
        assert_eq!(crc32c(&zeros), 0x8A91_36AA);

        let ones = [0xFFu8; 32];
        assert_eq!(crc32c(&ones), 0x62A8_AB43);

        let ascending: [u8; 32] = std::array::from_fn(narrow);
        assert_eq!(crc32c(&ascending), 0x46DD_794E);

        let descending: [u8; 32] = std::array::from_fn(|index| narrow(31 - index));
        assert_eq!(crc32c(&descending), 0x113F_DB5C);

        // Incremental append matches single-shot across all split points.
        for split in 0..=ascending.len() {
            let combined = crc32c_append(crc32c(&ascending[..split]), &ascending[split..]);
            assert_eq!(combined, 0x46DD_794E, "split={split}");
        }
    }
}
