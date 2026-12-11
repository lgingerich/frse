//! `SymbolTable` wire serialization, deserialization, and strict token-stream validation for
//! untrusted inputs.

use std::ops::Range;

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{
    PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolTable, SymbolWidth, symbol_table_capacity, u12_byte_offset,
};
use crate::errors::FrseError;
use crate::util::wire::{CountingSink, WireReader, WireSink};
use crate::util::{narrow, u64_to_usize};

impl SymbolTable {
    /// Overflow-checked packed payload byte length for untrusted wire inputs.
    #[inline]
    pub(crate) fn checked_payload_byte_len(&self, total_tokens: usize) -> Result<usize, FrseError> {
        match self.width {
            SymbolWidth::U8 => Ok(total_tokens),
            SymbolWidth::U12 => {
                let bytes = (total_tokens as u64)
                    .checked_mul(3)
                    .map(|nibbles| nibbles.div_ceil(2))
                    .and_then(|bytes_u64| usize::try_from(bytes_u64).ok())
                    .ok_or(FrseError::CorruptBlock {
                        detail: "U12 symbol payload byte length overflow",
                    })?;
                assert_eq!(
                    bytes,
                    self.payload_byte_len(total_tokens),
                    "the checked and unchecked U12 payload formulas agree when no overflow occurs"
                );
                Ok(bytes)
            }
        }
    }

    /// Exact serialized byte length of this dictionary on the wire.
    #[must_use]
    pub(crate) fn wire_len(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        u64_to_usize(sink.written_bytes())
    }

    /// Assert the rules [`Self::read_wire`] enforces, so no writer emits a table its reader
    /// rejects: at most `SYMBOLS_MAX` phrases (256 for `U8`), none empty or longer than
    /// `PHRASE_LEN_MAX`, and `len_max` equal to the longest phrase.
    pub(crate) fn assert_wire_rules(&self) {
        let symbol_count = usize::from(self.symbol_count);
        assert!(
            symbol_count <= SYMBOLS_MAX,
            "a symbol table holds at most SYMBOLS_MAX phrases"
        );
        if self.width == SymbolWidth::U8 {
            assert!(symbol_count <= 256, "U8 symbol codes are one byte");
        }
        let mut actual_len_max = 0u8;
        for &phrase_len in &self.lens_pad[..symbol_count] {
            assert!(phrase_len > 0, "no symbol phrase is empty");
            assert!(
                phrase_len <= PHRASE_LEN_MAX,
                "a symbol phrase fits one 16-byte table entry"
            );
            actual_len_max = actual_len_max.max(phrase_len);
        }
        assert_eq!(
            self.len_max, actual_len_max,
            "len_max is the longest phrase's length"
        );
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        self.assert_wire_rules();
        if out.is_counting() {
            if self.symbol_count == 0 {
                out.skip_bytes(size_of::<u16>());
                return;
            }
            let symbol_count = usize::from(self.symbol_count);
            let phrase_bytes: usize = self.lens_pad[..symbol_count]
                .iter()
                .map(|&len| usize::from(len))
                .sum();
            // u16 symbol_count + u8 width_tag + u8 len_max + symbol_count lens + phrase_bytes
            out.skip_bytes(size_of::<u16>() + 2 + symbol_count + phrase_bytes);
            return;
        }
        out.write_u16_le(self.symbol_count);
        if self.symbol_count == 0 {
            return;
        }
        let symbol_count = usize::from(self.symbol_count);
        let width_tag = match self.width {
            SymbolWidth::U8 => 0u8,
            SymbolWidth::U12 => 1u8,
        };
        out.push_byte(width_tag);
        out.push_byte(self.len_max);
        out.extend_bytes(&self.lens_pad[..symbol_count]);
        for symbol_index in 0..symbol_count {
            let phrase_len = usize::from(self.lens_pad[symbol_index]);
            out.extend_bytes(&self.table16[symbol_index][..phrase_len]);
        }
    }

    /// Parse and strictly validate a dictionary's wire slices without allocating decode tables.
    /// Returns `Ok(None)` when `symbol_count == 0`.
    fn parse_wire_slices<'a>(
        reader: &mut WireReader<'a>,
    ) -> Result<Option<WireSlices<'a>>, FrseError> {
        let symbol_count = usize::from(reader.read_u16_le()?);
        if symbol_count == 0 {
            return Ok(None);
        }
        if symbol_count > SYMBOLS_MAX {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary exceeds 4096 entries",
            });
        }
        let width_tag = reader.read_u8()?;
        let len_max = reader.read_u8()?;
        if !(1..=PHRASE_LEN_MAX).contains(&len_max) {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len out of 1..=16 range",
            });
        }
        let width = match width_tag {
            0 => {
                if symbol_count > 256 {
                    return Err(FrseError::CorruptBlock {
                        detail: "SymbolWidth::U8 dictionary exceeds 256 symbols",
                    });
                }
                SymbolWidth::U8
            }
            1 => SymbolWidth::U12,
            other => {
                return Err(FrseError::InvalidTag {
                    field: "SymbolWidth",
                    tag: other,
                });
            }
        };

        let raw_lens = reader.read_bytes(symbol_count)?;
        let mut total_bytes = 0usize;
        let mut actual_len_max = 0u8;
        for &phrase_len in raw_lens {
            if !(1..=len_max).contains(&phrase_len) {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            actual_len_max = actual_len_max.max(phrase_len);
            total_bytes += usize::from(phrase_len);
        }
        if actual_len_max != len_max {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases",
            });
        }

        let raw_bytes = reader.read_bytes(total_bytes)?;
        Ok(Some(WireSlices {
            width,
            len_max,
            lens: raw_lens,
            phrases: raw_bytes,
        }))
    }

    /// Deserialize and validate a dictionary from `reader` in-place, reusing `self`'s `lens_pad`
    /// and `table16` buffers (zero heap allocation after warmup).
    pub(crate) fn reload_from_wire(
        &mut self,
        reader: &mut WireReader<'_>,
    ) -> Result<(), FrseError> {
        let Some(WireSlices {
            width,
            len_max,
            lens: raw_lens,
            phrases: raw_bytes,
        }) = Self::parse_wire_slices(reader)?
        else {
            self.width = SymbolWidth::U8;
            self.lens_pad.clear();
            self.table16.clear();
            self.symbol_count = 0;
            self.len_max = 0;
            self.present_bytes = std::sync::OnceLock::new();
            return Ok(());
        };
        let symbol_count = raw_lens.len();
        let table_capacity = symbol_table_capacity(width, symbol_count);
        self.lens_pad.clear();
        self.lens_pad.resize(table_capacity, 0);
        self.lens_pad[..symbol_count].copy_from_slice(raw_lens);
        self.table16.clear();
        self.table16.resize(table_capacity, [0u8; 16]);
        let mut offset = 0usize;
        for symbol_index in 0..symbol_count {
            let phrase_len = usize::from(self.lens_pad[symbol_index]);
            self.table16[symbol_index][..phrase_len]
                .copy_from_slice(&raw_bytes[offset..offset + phrase_len]);
            offset += phrase_len;
        }
        self.width = width;
        self.symbol_count = narrow(symbol_count);
        self.len_max = len_max;
        self.present_bytes = std::sync::OnceLock::new();
        Ok(())
    }

    /// Validate a contiguous `U8` token slice against `symbol_count` and (when `CHECK_NON_ASCII`
    /// is `true`) `non_ascii_bits`, returning the exact decoded byte length.
    #[inline(always)]
    pub(crate) fn validate_tokens_u8<const CHECK_NON_ASCII: bool>(
        &self,
        compressed: &[u8],
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        let symbol_count = usize::from(self.symbol_count);
        if symbol_count == 256 && !CHECK_NON_ASCII {
            let (_, lens) = self.tables_u8();
            let mut decoded = 0u64;
            for &code in compressed {
                decoded += u64::from(lens[usize::from(code)]);
            }
            return Ok(decoded);
        }
        let mut decoded = 0u64;
        for &code in compressed {
            let idx = usize::from(code);
            if idx >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol code out of dictionary bounds",
                });
            }
            if CHECK_NON_ASCII && (non_ascii_bits[idx >> 6] & (1u64 << (idx & 63))) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "all_ascii flag set with non-ASCII symbol phrase",
                });
            }
            decoded += self.phrase_len(idx) as u64;
        }
        Ok(decoded)
    }

    /// Validate a `U12` token range `tokens` in `payload` against `symbol_count` and (when
    /// `CHECK_NON_ASCII` is `true`) `non_ascii_bits`, returning the exact decoded byte length.
    #[inline(always)]
    pub(crate) fn validate_tokens_u12<const CHECK_NON_ASCII: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        let symbol_count = usize::from(self.symbol_count);
        let lens = &self.lens_pad;
        let Range {
            start: mut token_index,
            end: token_end,
        } = tokens;
        let mut decoded = 0u64;
        if token_index < token_end && (token_index & 1) != 0 {
            let code = read_u12_token(payload, token_index);
            if code >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol code out of dictionary bounds",
                });
            }
            if CHECK_NON_ASCII && (non_ascii_bits[code >> 6] & (1u64 << (code & 63))) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "all_ascii flag set with non-ASCII symbol phrase",
                });
            }
            decoded += u64::from(lens[code]);
            token_index += 1;
        }
        let pairs = (token_end - token_index) / 2;
        if pairs > 0 {
            let byte_start = u12_byte_offset(token_index);
            let (triples, _) = payload[byte_start..byte_start + pairs * 3].as_chunks::<3>();
            for triple in triples {
                let (code0, code1) = unpack_u12_pair(*triple);
                if code0 >= symbol_count || code1 >= symbol_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "symbol code out of dictionary bounds",
                    });
                }
                if CHECK_NON_ASCII
                    && (((non_ascii_bits[code0 >> 6] & (1u64 << (code0 & 63))) != 0)
                        || ((non_ascii_bits[code1 >> 6] & (1u64 << (code1 & 63))) != 0))
                {
                    return Err(FrseError::CorruptBlock {
                        detail: "all_ascii flag set with non-ASCII symbol phrase",
                    });
                }
                decoded += u64::from(lens[code0]) + u64::from(lens[code1]);
            }
            token_index += pairs * 2;
        }
        if token_index < token_end {
            let code = read_u12_token(payload, token_index);
            if code >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol code out of dictionary bounds",
                });
            }
            if CHECK_NON_ASCII && (non_ascii_bits[code >> 6] & (1u64 << (code & 63))) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "all_ascii flag set with non-ASCII symbol phrase",
                });
            }
            decoded += u64::from(lens[code]);
        }
        Ok(decoded)
    }

    /// Validate that every code in `0..total_tokens` of `payload` is `< self.symbol_count` and
    /// (when `non_ascii_bits` is `Some`) does not reference any non-ASCII symbol.
    pub(crate) fn validate_all_stream_codes(
        &self,
        payload: &[u8],
        total_tokens: usize,
        non_ascii_bits: Option<&[u64; 64]>,
    ) -> Result<(), FrseError> {
        if total_tokens == 0 {
            return Ok(());
        }
        const EMPTY_BITS: [u64; 64] = [0u64; 64];
        match (self.width, non_ascii_bits) {
            (SymbolWidth::U8, None) => {
                if usize::from(self.symbol_count) == 256 {
                    return Ok(());
                }
                let _ = self.validate_tokens_u8::<false>(&payload[..total_tokens], &EMPTY_BITS)?;
            }
            (SymbolWidth::U8, Some(bits)) => {
                let _ = self.validate_tokens_u8::<true>(&payload[..total_tokens], bits)?;
            }
            (SymbolWidth::U12, None) => {
                let _ = self.validate_tokens_u12::<false>(payload, 0..total_tokens, &EMPTY_BITS)?;
            }
            (SymbolWidth::U12, Some(bits)) => {
                let _ = self.validate_tokens_u12::<true>(payload, 0..total_tokens, bits)?;
            }
        }
        Ok(())
    }
}

/// A serialized dictionary's validated wire slices, borrowed before any decode table exists.
struct WireSlices<'a> {
    width: SymbolWidth,
    len_max: u8,
    /// One phrase length per symbol, so its length is the symbol count.
    lens: &'a [u8],
    /// Every phrase's bytes, back to back.
    phrases: &'a [u8],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_wire_for_test(bytes: &[u8]) -> Result<SymbolTable, FrseError> {
        let mut t = SymbolTable::empty();
        t.reload_from_wire(&mut WireReader::new(bytes))?;
        Ok(t)
    }

    #[test]
    fn read_wire_rejects_malformed_dictionaries() {
        // `symbol_count = 4097` (more than 4096).
        let mut buffer = (4097u16).to_le_bytes().to_vec();
        buffer.extend_from_slice(&[0, 1]);
        assert!(matches!(
            read_wire_for_test(&buffer),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 0` with `symbol_count = 1`.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 0, 1, b'a']),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 17` (more than 16).
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 17, 1, b'a']),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Non-canonical `len_max` (claims 8, but the longest phrase is 1).
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 8, 1, b'a']),
            Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases"
            })
        ));

        // A symbol length of 0.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 8, 0]),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Invalid `width_tag = 2`.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 2, 8, 1, b'a']),
            Err(FrseError::InvalidTag { tag: 2, .. })
        ));

        // 1-symbol U12 dictionary allocates only the smallest power-of-two tier (16 entries).
        let symbol_table = read_wire_for_test(&[1, 0, 1, 1, 1, b'a'])
            .expect("1-symbol U12 symbol table should parse");
        assert_eq!(symbol_table.width, SymbolWidth::U12);
        assert_eq!(symbol_table.table_capacity(), 16);
    }

    #[test]
    fn write_wire_counting_sink_matches_vec_len() {
        use crate::util::bytes::SipHasher24;
        use crate::util::wire::CountingSink;

        let empty = SymbolTable::empty();
        let u8_table =
            read_wire_for_test(&[2, 0, 0, 3, 1, 3, b'x', b'a', b'b', b'c']).expect("u8 table");
        let u12_table =
            read_wire_for_test(&[2, 0, 1, 2, 2, 1, b'h', b'i', b'!']).expect("u12 table");

        for table in [&empty, &u8_table, &u12_table] {
            let mut wire = Vec::new();
            table.write_wire(&mut wire);

            let mut counter = CountingSink::default();
            table.write_wire(&mut counter);
            assert_eq!(counter.written_bytes(), wire.len() as u64);

            let mut direct_hash = SipHasher24::with_frse_keys();
            table.write_wire(&mut direct_hash);
            let mut vec_hash = SipHasher24::with_frse_keys();
            vec_hash.write(&wire);
            assert_eq!(direct_hash.finish(), vec_hash.finish());
        }
    }
}
