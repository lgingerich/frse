//! Pure safe-Rust CRC32C (Castagnoli, reflected polynomial `0x82F6_3B78`) using compile-time
//! slicing-by-8 lookup tables (zero `unsafe`, zero runtime initialization).

const POLY_REV: u32 = 0x82F6_3B78;

const fn build_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY_REV;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
}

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
    for c in chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ state;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        state = TABLES[7][(lo & 0xFF) as usize]
            ^ TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ TABLES[4][(lo >> 24) as usize]
            ^ TABLES[3][(hi & 0xFF) as usize]
            ^ TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ TABLES[0][(hi >> 24) as usize];
    }
    for &b in tail {
        state = (state >> 8) ^ TABLES[0][((state ^ u32::from(b)) & 0xFF) as usize];
    }
    !state
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let inc: [u8; 32] = std::array::from_fn(|i| i as u8);
        assert_eq!(crc32c(&inc), 0x46DD_794E);

        let dec: [u8; 32] = std::array::from_fn(|i| (31 - i) as u8);
        assert_eq!(crc32c(&dec), 0x113F_DB5C);

        // Incremental append matches single-shot across all split points.
        for split in 0..=inc.len() {
            let h = crc32c_append(crc32c(&inc[..split]), &inc[split..]);
            assert_eq!(h, 0x46DD_794E, "split={split}");
        }
    }
}
