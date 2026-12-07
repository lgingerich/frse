//! Pure safe-Rust CRC32C (Castagnoli, reflected polynomial `0x82F6_3B78`) using compile-time
//! slicing-by-8 lookup tables (zero `unsafe`, zero runtime initialization).

/// The Castagnoli polynomial `0x1EDC_6F41` with its bits reversed, as the LSB-first (reflected)
/// CRC algorithm below needs.
const REVERSED_POLYNOMIAL: u32 = 0x82F6_3B78;

/// Build the slicing-by-8 tables: `tables[0]` is the classic byte-at-a-time table, and
/// `tables[k][b]` is the CRC of byte `b` followed by `k` zero bytes, so eight lookups advance the
/// CRC by eight bytes at once.
const fn build_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut byte = 0u32;
    while byte < 256 {
        let mut crc = byte;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ REVERSED_POLYNOMIAL;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][byte as usize] = crc;
        byte += 1;
    }

    let mut table_index = 1usize;
    while table_index < 8 {
        let mut byte_index = 0usize;
        while byte_index < 256 {
            let previous = tables[table_index - 1][byte_index];
            tables[table_index][byte_index] =
                (previous >> 8) ^ tables[0][(previous & 0xFF) as usize];
            byte_index += 1;
        }
        table_index += 1;
    }
    tables
}

/// Slicing-by-8 lookup tables, built at compile time (see [`build_tables`]).
static TABLES: [[u32; 256]; 8] = build_tables();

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
    let mut state = !crc;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let low_word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ state;
        let high_word = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        state = TABLES[7][(low_word & 0xFF) as usize]
            ^ TABLES[6][((low_word >> 8) & 0xFF) as usize]
            ^ TABLES[5][((low_word >> 16) & 0xFF) as usize]
            ^ TABLES[4][(low_word >> 24) as usize]
            ^ TABLES[3][(high_word & 0xFF) as usize]
            ^ TABLES[2][((high_word >> 8) & 0xFF) as usize]
            ^ TABLES[1][((high_word >> 16) & 0xFF) as usize]
            ^ TABLES[0][(high_word >> 24) as usize];
    }
    for &byte in tail {
        state = (state >> 8) ^ TABLES[0][((state ^ u32::from(byte)) & 0xFF) as usize];
    }
    !state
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
