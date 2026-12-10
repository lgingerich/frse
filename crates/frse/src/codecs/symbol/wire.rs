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

    /// Strictly validate and advance past a serialized dictionary in `reader` without allocating
    /// any heap buffers. Returns the number of symbols (`0..=4096`).
    pub(crate) fn skip_wire(reader: &mut WireReader<'_>) -> Result<usize, FrseError> {
        Ok(Self::parse_wire_slices(reader)?.map_or(0, |slices| slices.lens.len()))
    }

    /// Deserialize and strictly validate a dictionary from `reader`.
    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, FrseError> {
        let Some(WireSlices {
            width,
            len_max,
            lens: raw_lens,
            phrases: raw_bytes,
        }) = Self::parse_wire_slices(reader)?
        else {
            return Ok(Self::empty());
        };
        let symbol_count = raw_lens.len();
        let table_capacity = symbol_table_capacity(width, symbol_count);
        let mut lens_pad = vec![0u8; table_capacity];
        lens_pad[..symbol_count].copy_from_slice(raw_lens);
        let mut table16 = vec![[0u8; 16]; table_capacity];
        let mut offset = 0usize;
        for symbol_index in 0..symbol_count {
            let phrase_len = usize::from(lens_pad[symbol_index]);
            table16[symbol_index][..phrase_len]
                .copy_from_slice(&raw_bytes[offset..offset + phrase_len]);
            offset += phrase_len;
        }
        assert_eq!(
            offset,
            raw_bytes.len(),
            "parse_wire_slices read exactly the sum of the phrase lengths"
        );

        Ok(Self::new(
            width,
            lens_pad,
            table16,
            narrow(symbol_count),
            len_max,
        ))
    }

    /// Validate a continuous per-row symbol stream (`offsets` holds token offsets) against every
    /// row's expected residual length `residual_len(row_id)`, dictionary bounds, and canonical
    /// `U12` tail padding. Caller has already verified
    /// `payload.len() == self.payload_byte_len(total_tokens)`.
    pub(crate) fn validate_rows_stream(
        &self,
        payload: &[u8],
        token_offsets: &[u32],
        row_count: usize,
        residual_len: impl Fn(usize) -> usize,
    ) -> Result<(), FrseError> {
        let symbol_count = usize::from(self.symbol_count);
        assert_eq!(
            token_offsets.len(),
            row_count + 1,
            "token offsets hold a leading 0 plus one end per row"
        );
        let total_tokens = token_offsets[row_count] as usize;
        assert_eq!(
            payload.len(),
            self.payload_byte_len(total_tokens),
            "the caller verified the payload length against the token count"
        );
        if total_tokens > 0 && symbol_count == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "Symbol residual present with empty symbol dictionary",
            });
        }
        // An odd U12 token count leaves the last byte's high nibble as padding (the payload is
        // non-empty then, so the last-byte index holds).
        let u12_padding_nibble = self.width == SymbolWidth::U12 && (total_tokens & 1) == 1;
        if u12_padding_nibble && (payload[payload.len() - 1] >> 4) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "non-zero padding nibble after trailing U12 symbol code",
            });
        }
        for row_id in 0..row_count {
            let expected = residual_len(row_id);
            let tokens = token_offsets[row_id] as usize..token_offsets[row_id + 1] as usize;
            if expected == 0 {
                if !tokens.is_empty() {
                    return Err(FrseError::CorruptBlock {
                        detail: "non-empty symbol payload for empty residual",
                    });
                }
                continue;
            }
            let decoded = match self.width {
                SymbolWidth::U8 => self.validate_rows_stream_u8(&payload[tokens])?,
                SymbolWidth::U12 => self.validate_rows_stream_u12(payload, tokens)?,
            };
            if decoded != expected as u64 {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol payload decoded length does not match row length",
                });
            }
        }
        Ok(())
    }

    /// Decoded length of one `U8` row's codes, rejecting codes outside the dictionary.
    #[inline]
    fn validate_rows_stream_u8(&self, compressed: &[u8]) -> Result<u64, FrseError> {
        let symbol_count = usize::from(self.symbol_count);
        let mut decoded = 0u64;
        for &code in compressed {
            let symbol_index = usize::from(code);
            if symbol_index >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "U8 symbol code out of dictionary bounds",
                });
            }
            decoded += u64::from(self.lens_pad[symbol_index]);
        }
        Ok(decoded)
    }

    /// Decoded length of one `U12` row's `tokens` (an odd leading token, whole pairs, then an
    /// odd trailing token), rejecting codes outside the dictionary.
    #[inline]
    fn validate_rows_stream_u12(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
    ) -> Result<u64, FrseError> {
        let symbol_count = usize::from(self.symbol_count);
        let Range {
            start: mut token_index,
            end: token_end,
        } = tokens;
        let mut decoded = 0u64;
        if token_index < token_end && (token_index & 1) != 0 {
            let code = read_u12_token(payload, token_index);
            if code >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "U12 symbol code out of dictionary bounds",
                });
            }
            decoded += u64::from(self.lens_pad[code]);
            token_index += 1;
        }
        let mut byte_offset = u12_byte_offset(token_index);
        while token_index + 2 <= token_end {
            let (code0, code1) = unpack_u12_pair([
                payload[byte_offset],
                payload[byte_offset + 1],
                payload[byte_offset + 2],
            ]);
            if code0 >= symbol_count || code1 >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "U12 symbol code out of dictionary bounds",
                });
            }
            decoded += u64::from(self.lens_pad[code0]) + u64::from(self.lens_pad[code1]);
            byte_offset += 3;
            token_index += 2;
        }
        if token_index < token_end {
            let code = read_u12_token(payload, token_index);
            if code >= symbol_count {
                return Err(FrseError::CorruptBlock {
                    detail: "trailing U12 symbol code out of dictionary bounds",
                });
            }
            decoded += u64::from(self.lens_pad[code]);
        }
        Ok(decoded)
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

    #[test]
    fn read_wire_rejects_malformed_dictionaries() {
        // `symbol_count = 4097` (more than 4096).
        let mut buffer = (4097u16).to_le_bytes().to_vec();
        buffer.extend_from_slice(&[0, 1]);
        assert!(matches!(
            SymbolTable::read_wire(&mut WireReader::new(&buffer)),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 0` with `symbol_count = 1`.
        assert!(matches!(
            SymbolTable::read_wire(&mut WireReader::new(&[1, 0, 0, 0, 1, b'a'])),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 17` (more than 16).
        assert!(matches!(
            SymbolTable::read_wire(&mut WireReader::new(&[1, 0, 0, 17, 1, b'a'])),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Non-canonical `len_max` (claims 8, but the longest phrase is 1).
        assert!(matches!(
            SymbolTable::read_wire(&mut WireReader::new(&[1, 0, 0, 8, 1, b'a'])),
            Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases"
            })
        ));

        // A symbol length of 0.
        assert!(matches!(
            SymbolTable::read_wire(&mut WireReader::new(&[1, 0, 0, 8, 0])),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Invalid `width_tag = 2`.
        assert!(matches!(
            SymbolTable::read_wire(&mut WireReader::new(&[1, 0, 2, 8, 1, b'a'])),
            Err(FrseError::InvalidTag { tag: 2, .. })
        ));

        // 1-symbol U12 dictionary allocates only the smallest power-of-two tier (16 entries).
        let symbol_table = SymbolTable::read_wire(&mut WireReader::new(&[1, 0, 1, 1, 1, b'a']))
            .expect("1-symbol U12 symbol table should parse");
        assert_eq!(symbol_table.width, SymbolWidth::U12);
        assert_eq!(symbol_table.table_capacity(), 16);
        let mut skip_reader = WireReader::new(&[1, 0, 1, 1, 1, b'a']);
        assert_eq!(
            SymbolTable::skip_wire(&mut skip_reader).expect("skip_wire"),
            1
        );
    }

    #[test]
    fn write_wire_counting_sink_matches_vec_len() {
        use crate::util::bytes::SipHasher24;
        use crate::util::wire::CountingSink;

        let empty = SymbolTable::empty();
        let u8_table = SymbolTable::read_wire(&mut WireReader::new(&[
            2, 0, 0, 3, 1, 3, b'x', b'a', b'b', b'c',
        ]))
        .expect("u8 table");
        let u12_table =
            SymbolTable::read_wire(&mut WireReader::new(&[2, 0, 1, 2, 2, 1, b'h', b'i', b'!']))
                .expect("u12 table");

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
