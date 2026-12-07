//! `SymbolTable` and `SeedDictionary` wire serialization, deserialization, and strict token-stream
//! validation for untrusted inputs.

use std::sync::{Arc, OnceLock};

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{
    PHRASE_LEN_MAX, SYMBOLS_MAX, SeedDictionary, SymbolTable, SymbolWidth, symbol_table_capacity,
    u12_byte_offset,
};
use crate::errors::CodecError;
use crate::util::bytes::siphash24_128;
use crate::util::wire::{CountingSink, WireReader, WireSink};
use crate::util::{narrow, u64_to_usize};

const SEED_MAGIC: &[u8; 4] = b"FSD1";

impl SeedDictionary {
    /// Serialize this seed dictionary into a self-describing byte stream.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(u64_to_usize(self.compressed_bytes()));
        self.write_wire(&mut out);
        out
    }

    /// Deserialize and validate a seed dictionary from bytes produced by [`Self::to_bytes`].
    ///
    /// Encoder lookup tables are deferred lazily until first encode so read-only query/decode
    /// paths incur zero encoder build cost or memory.
    ///
    /// # Errors
    /// Returns [`CodecError`] on invalid magic, truncated data, corrupt symbol tables, or
    /// unexpected trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        if bytes.len() < 4 || &bytes[..4] != SEED_MAGIC {
            return Err(CodecError::InvalidHeader);
        }
        let mut reader = WireReader::new(bytes);
        let _magic = reader.read_array::<4>()?;
        let symbol_table = SymbolTable::read_wire(&mut reader)?;
        reader.finish()?;
        let fingerprint = symbol_table.fingerprint();
        Ok(Self {
            symbol_table: Arc::new(symbol_table),
            encoder: Arc::new(OnceLock::new()),
            fingerprint,
        })
    }

    fn write_wire(&self, out: &mut impl WireSink) {
        out.extend_bytes(SEED_MAGIC);
        self.symbol_table.write_wire(out);
    }

    /// Exact serialized byte length of [`Self::to_bytes`].
    #[must_use]
    pub fn compressed_bytes(&self) -> u64 {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.written_bytes()
    }
}

impl SymbolTable {
    /// Overflow-checked packed payload byte length for untrusted wire inputs.
    #[inline]
    pub(crate) fn checked_payload_byte_len(
        &self,
        total_tokens: usize,
    ) -> Result<usize, CodecError> {
        match self.width {
            SymbolWidth::U8 => Ok(total_tokens),
            SymbolWidth::U12 => {
                let bytes = (total_tokens as u64)
                    .checked_mul(3)
                    .map(|nibbles| nibbles.div_ceil(2))
                    .and_then(|bytes_u64| usize::try_from(bytes_u64).ok())
                    .ok_or(CodecError::CorruptBlock {
                        detail: "U12 symbol payload byte length overflow",
                    })?;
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

    /// Deterministic 128-bit SipHash-2-4 fingerprint over the canonical wire representation.
    #[must_use]
    pub(crate) fn fingerprint(&self) -> u128 {
        let mut buf = Vec::with_capacity(self.wire_len());
        self.write_wire(&mut buf);
        siphash24_128(&buf)
    }

    /// Assert the rules [`Self::read_wire`] enforces, so no writer emits a table its reader
    /// rejects: at most `SYMBOLS_MAX` phrases (256 for `U8`), none empty or longer than
    /// `PHRASE_LEN_MAX`, and `max_len` equal to the longest phrase.
    pub(crate) fn assert_wire_rules(&self) {
        let symbol_count = usize::from(self.symbol_count);
        assert!(
            symbol_count <= SYMBOLS_MAX,
            "a symbol table holds at most SYMBOLS_MAX phrases"
        );
        if self.width == SymbolWidth::U8 {
            assert!(symbol_count <= 256, "U8 symbol codes are one byte");
        }
        let mut actual_max_len = 0u8;
        for &phrase_len in &self.lens_pad[..symbol_count] {
            assert!(phrase_len > 0, "no symbol phrase is empty");
            assert!(
                phrase_len <= PHRASE_LEN_MAX,
                "a symbol phrase fits one 16-byte table entry"
            );
            actual_max_len = actual_max_len.max(phrase_len);
        }
        assert_eq!(
            self.max_len, actual_max_len,
            "max_len is the longest phrase's length"
        );
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        self.assert_wire_rules();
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
        out.push_byte(self.max_len);
        out.extend_bytes(&self.lens_pad[..symbol_count]);
        for symbol_idx in 0..symbol_count {
            let phrase_len = usize::from(self.lens_pad[symbol_idx]);
            out.extend_bytes(&self.table16[symbol_idx][..phrase_len]);
        }
    }

    /// Parse and strictly validate a dictionary's wire slices without allocating decode tables.
    /// Returns `Ok(None)` when `symbol_count == 0`.
    #[allow(clippy::type_complexity)]
    fn parse_wire_slices<'a>(
        reader: &mut WireReader<'a>,
    ) -> Result<Option<(SymbolWidth, usize, u8, &'a [u8], &'a [u8])>, CodecError> {
        let symbol_count = usize::from(reader.read_u16_le()?);
        if symbol_count == 0 {
            return Ok(None);
        }
        if symbol_count > SYMBOLS_MAX {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary exceeds 4096 entries",
            });
        }
        let width_tag = reader.read_u8()?;
        let max_len = reader.read_u8()?;
        if max_len == 0 || max_len > PHRASE_LEN_MAX {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len out of 1..=16 range",
            });
        }
        let width = match width_tag {
            0 => {
                if symbol_count > 256 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymbolWidth::U8 dictionary exceeds 256 symbols",
                    });
                }
                SymbolWidth::U8
            }
            1 => SymbolWidth::U12,
            other => {
                return Err(CodecError::InvalidTag {
                    field: "SymbolWidth",
                    tag: other,
                });
            }
        };

        let raw_lens = reader.read_bytes(symbol_count)?;
        let mut total_bytes = 0usize;
        let mut actual_max_len = 0u8;
        for &phrase_len in raw_lens {
            if phrase_len == 0 || phrase_len > max_len {
                return Err(CodecError::CorruptBlock {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            actual_max_len = actual_max_len.max(phrase_len);
            total_bytes += usize::from(phrase_len);
        }
        if actual_max_len != max_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases",
            });
        }

        let raw_bytes = reader.read_bytes(total_bytes)?;
        Ok(Some((width, symbol_count, max_len, raw_lens, raw_bytes)))
    }

    /// Strictly validate and advance past a serialized dictionary in `reader` without allocating
    /// any heap buffers. Returns the number of symbols (`0..=4096`).
    pub(crate) fn skip_wire(reader: &mut WireReader<'_>) -> Result<usize, CodecError> {
        Ok(Self::parse_wire_slices(reader)?.map_or(0, |(_, symbol_count, _, _, _)| symbol_count))
    }

    /// Deserialize and strictly validate a dictionary from `reader`.
    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        let Some((width, symbol_count, max_len, raw_lens, raw_bytes)) =
            Self::parse_wire_slices(reader)?
        else {
            return Ok(Self::empty());
        };
        let table_cap = symbol_table_capacity(width, symbol_count);
        let mut lens_pad = vec![0u8; table_cap];
        lens_pad[..symbol_count].copy_from_slice(raw_lens);
        let mut table16 = vec![[0u8; 16]; table_cap];
        let mut offset = 0usize;
        for symbol_idx in 0..symbol_count {
            let phrase_len = usize::from(lens_pad[symbol_idx]);
            table16[symbol_idx][..phrase_len]
                .copy_from_slice(&raw_bytes[offset..offset + phrase_len]);
            offset += phrase_len;
        }

        Ok(Self {
            width,
            lens_pad,
            table16,
            symbol_count: narrow(symbol_count),
            max_len,
        })
    }

    /// Validate a continuous per-row symbol stream (`offsets` holds token offsets) against every
    /// row's expected residual length `residual_len(row_id)`, dictionary bounds, and canonical
    /// `U12` tail padding. Caller has already verified
    /// `payload.len() == self.payload_byte_len(total_tokens)`.
    pub(crate) fn validate_rows_stream(
        &self,
        payload: &[u8],
        offsets: &[u32],
        num_rows: usize,
        residual_len: impl Fn(usize) -> usize,
    ) -> Result<(), CodecError> {
        let symbol_count = usize::from(self.symbol_count);
        assert_eq!(
            offsets.len(),
            num_rows + 1,
            "token offsets hold a leading 0 plus one end per row"
        );
        let total_tokens = offsets[num_rows] as usize;
        assert_eq!(
            payload.len(),
            self.payload_byte_len(total_tokens),
            "the caller verified the payload length against the token count"
        );
        if total_tokens > 0 && symbol_count == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "Symbol residual present with empty symbol dictionary",
            });
        }
        match self.width {
            SymbolWidth::U8 => {
                for row_id in 0..num_rows {
                    let expected = residual_len(row_id);
                    let compressed =
                        &payload[offsets[row_id] as usize..offsets[row_id + 1] as usize];
                    if expected == 0 {
                        if !compressed.is_empty() {
                            return Err(CodecError::CorruptBlock {
                                detail: "non-empty symbol payload for empty residual",
                            });
                        }
                        continue;
                    }
                    let mut decoded = 0u64;
                    for &code in compressed {
                        let symbol_idx = usize::from(code);
                        if symbol_idx >= symbol_count {
                            return Err(CodecError::CorruptBlock {
                                detail: "U8 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[symbol_idx]);
                    }
                    if decoded != expected as u64 {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                }
            }
            SymbolWidth::U12 => {
                if (total_tokens & 1) == 1 && (payload[payload.len() - 1] >> 4) != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "non-zero padding nibble after trailing U12 symbol code",
                    });
                }
                for row_id in 0..num_rows {
                    let expected = residual_len(row_id);
                    let mut token_idx = offsets[row_id] as usize;
                    let token_end = offsets[row_id + 1] as usize;
                    if expected == 0 {
                        if token_idx != token_end {
                            return Err(CodecError::CorruptBlock {
                                detail: "non-empty symbol payload for empty residual",
                            });
                        }
                        continue;
                    }
                    let mut decoded = 0u64;
                    if token_idx < token_end && (token_idx & 1) != 0 {
                        let code = read_u12_token(payload, token_idx);
                        if code >= symbol_count {
                            return Err(CodecError::CorruptBlock {
                                detail: "U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[code]);
                        token_idx += 1;
                    }
                    let mut byte_pos = u12_byte_offset(token_idx);
                    while token_idx + 2 <= token_end {
                        let (code0, code1) = unpack_u12_pair([
                            payload[byte_pos],
                            payload[byte_pos + 1],
                            payload[byte_pos + 2],
                        ]);
                        if code0 >= symbol_count || code1 >= symbol_count {
                            return Err(CodecError::CorruptBlock {
                                detail: "U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded +=
                            u64::from(self.lens_pad[code0]) + u64::from(self.lens_pad[code1]);
                        byte_pos += 3;
                        token_idx += 2;
                    }
                    if token_idx < token_end {
                        let code = read_u12_token(payload, token_idx);
                        if code >= symbol_count {
                            return Err(CodecError::CorruptBlock {
                                detail: "trailing U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[code]);
                    }
                    if decoded != expected as u64 {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CodecConfig;

    #[test]
    fn read_wire_rejects_malformed_dictionaries() {
        // symbol_count = 4097 (> 4096)
        let mut buf = (4097u16).to_le_bytes().to_vec();
        buf.extend_from_slice(&[0, 1]);
        let mut reader = WireReader::new(&buf);
        assert!(matches!(
            SymbolTable::read_wire(&mut reader),
            Err(CodecError::CorruptBlock { .. })
        ));

        // max_len = 0 with symbol_count = 1
        let mut reader = WireReader::new(&[1, 0, 0, 0, 1, b'a']);
        assert!(matches!(
            SymbolTable::read_wire(&mut reader),
            Err(CodecError::CorruptBlock { .. })
        ));

        // max_len = 17 (> 16)
        let mut reader = WireReader::new(&[1, 0, 0, 17, 1, b'a']);
        assert!(matches!(
            SymbolTable::read_wire(&mut reader),
            Err(CodecError::CorruptBlock { .. })
        ));

        // non-canonical max_len (claims 8, longest phrase is 1)
        let mut reader = WireReader::new(&[1, 0, 0, 8, 1, b'a']);
        assert!(matches!(
            SymbolTable::read_wire(&mut reader),
            Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases"
            })
        ));

        // symbol length = 0
        let mut reader = WireReader::new(&[1, 0, 0, 8, 0]);
        assert!(matches!(
            SymbolTable::read_wire(&mut reader),
            Err(CodecError::CorruptBlock { .. })
        ));

        // invalid width_tag = 2
        let mut reader = WireReader::new(&[1, 0, 2, 8, 1, b'a']);
        assert!(matches!(
            SymbolTable::read_wire(&mut reader),
            Err(CodecError::InvalidTag { tag: 2, .. })
        ));

        // 1-symbol U12 dictionary allocates only the smallest power-of-two tier (16 entries).
        let mut reader = WireReader::new(&[1, 0, 1, 1, 1, b'a']);
        let symbol_table =
            SymbolTable::read_wire(&mut reader).expect("1-symbol U12 symbol table should parse");
        assert_eq!(symbol_table.width, SymbolWidth::U12);
        assert_eq!(symbol_table.table_cap(), 16);
        let mut skip_reader = WireReader::new(&[1, 0, 1, 1, 1, b'a']);
        assert_eq!(
            SymbolTable::skip_wire(&mut skip_reader).expect("skip_wire"),
            1
        );
    }

    #[test]
    fn seed_dictionary_wire_roundtrip_lazy_encoder_and_u12_universal_bytes() {
        // Build a rich ASCII corpus with 500+ distinct repeated 8-byte words so U12 wins cleanly.
        let words: Vec<String> = (0..600)
            .map(|word_idx| {
                let mut word = String::with_capacity(8);
                let mut state = (word_idx as u32).wrapping_mul(2_654_435_761) ^ 0x5A3C_1E7D;
                for _ in 0..8 {
                    let ascii_byte = b'a' + (state % 26) as u8;
                    word.push(ascii_byte as char);
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                }
                word
            })
            .collect();
        let rows: Vec<String> = (0..2048)
            .map(|row_idx| {
                format!(
                    "{}/{}/{}/{}/{}/{}/{}/{}",
                    words[(row_idx * 7) % words.len()],
                    words[(row_idx * 13 + 3) % words.len()],
                    words[(row_idx * 19 + 11) % words.len()],
                    words[(row_idx * 29 + 17) % words.len()],
                    words[(row_idx * 37 + 23) % words.len()],
                    words[(row_idx * 43 + 31) % words.len()],
                    words[(row_idx * 53 + 41) % words.len()],
                    words[(row_idx * 61 + 47) % words.len()],
                )
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
        let seed = SeedDictionary::train(&refs, &CodecConfig::default());
        assert_eq!(seed.symbol_width(), SymbolWidth::U12);

        // U12 seed must cover ALL 256 byte values even though training rows were pure ASCII.
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert!(seed.encoder().covers_all_bytes(&all_bytes));

        let wire = seed.to_bytes();
        assert_eq!(wire.len() as u64, seed.compressed_bytes());
        let restored = SeedDictionary::from_bytes(&wire).expect("seed roundtrip should succeed");
        assert_eq!(restored.fingerprint(), seed.fingerprint());
        assert_eq!(restored.symbol_count(), seed.symbol_count());
        assert_eq!(restored.symbol_width(), seed.symbol_width());
        // Encoder must remain lazily uninitialized after `from_bytes` until requested.
        assert!(restored.encoder.get().is_none());
        assert!(restored.encoder().covers_all_bytes(&all_bytes));
        assert!(restored.encoder.get().is_some());
    }
}
