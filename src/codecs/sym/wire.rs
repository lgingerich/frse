//! `SymDict` and `SeedDictionary` wire serialization, deserialization, and strict token-stream
//! validation for untrusted inputs.

use std::sync::{Arc, OnceLock};

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{MAX_PHRASE_LEN, MAX_SYMS, SeedDictionary, SymDict, SymWidth, sym_table_cap};
use crate::errors::CodecError;
use crate::util::bytes::siphash24_128;
use crate::util::wire::{CountingSink, WireReader, WireSink};

const SEED_MAGIC: &[u8; 4] = b"FSD1";

impl SeedDictionary {
    /// Serialize this seed dictionary into a self-describing byte stream.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.compressed_bytes());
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
        let dict = SymDict::read_wire(&mut reader)?;
        reader.finish()?;
        let fingerprint = dict.fingerprint();
        Ok(Self {
            dict: Arc::new(dict),
            encoder: Arc::new(OnceLock::new()),
            fingerprint,
        })
    }

    fn write_wire(&self, out: &mut impl WireSink) {
        out.extend_bytes(SEED_MAGIC);
        self.dict.write_wire(out);
    }

    /// Exact serialized byte length of [`Self::to_bytes`].
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.0
    }
}

impl SymDict {
    /// Overflow-checked packed payload byte length for untrusted wire inputs.
    #[inline]
    pub(crate) fn checked_payload_byte_len(
        &self,
        total_tokens: usize,
    ) -> Result<usize, CodecError> {
        match self.width {
            SymWidth::U8 => Ok(total_tokens),
            SymWidth::U12 => {
                let bytes = (total_tokens as u64)
                    .checked_mul(3)
                    .map(|n| n.div_ceil(2))
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or(CodecError::CorruptBlock {
                        detail: "U12 symbol payload byte length overflow",
                    })?;
                Ok(bytes)
            }
        }
    }

    /// Exact serialized byte length of this dictionary on the wire.
    #[must_use]
    pub(crate) fn wire_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.0
    }

    /// Deterministic 128-bit SipHash-2-4 fingerprint over the canonical wire representation.
    #[must_use]
    pub(crate) fn fingerprint(&self) -> u128 {
        let mut buf = Vec::with_capacity(self.wire_bytes());
        self.write_wire(&mut buf);
        siphash24_128(&buf)
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.write_u16_le(self.n_syms as u16);
        if self.n_syms == 0 {
            return;
        }
        let wtag = match self.width {
            SymWidth::U8 => 0u8,
            SymWidth::U12 => 1u8,
        };
        out.push_byte(wtag);
        out.push_byte(self.max_len);
        out.extend_bytes(&self.lens_pad[..self.n_syms]);
        for i in 0..self.n_syms {
            let l = usize::from(self.lens_pad[i]);
            out.extend_bytes(&self.table16[i][..l]);
        }
    }

    /// Parse and strictly validate a dictionary's wire slices without allocating decode tables.
    /// Returns `Ok(None)` when `n_syms == 0`.
    #[allow(clippy::type_complexity)]
    fn parse_wire_slices<'a>(
        reader: &mut WireReader<'a>,
    ) -> Result<Option<(SymWidth, usize, u8, &'a [u8], &'a [u8])>, CodecError> {
        let n_syms = usize::from(reader.read_u16_le()?);
        if n_syms == 0 {
            return Ok(None);
        }
        if n_syms > MAX_SYMS {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary exceeds 4096 entries",
            });
        }
        let wtag = reader.read_u8()?;
        let max_len = reader.read_u8()?;
        if max_len == 0 || max_len > MAX_PHRASE_LEN {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len out of 1..=16 range",
            });
        }
        let width = match wtag {
            0 => {
                if n_syms > 256 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymWidth::U8 dictionary exceeds 256 symbols",
                    });
                }
                SymWidth::U8
            }
            1 => SymWidth::U12,
            other => {
                return Err(CodecError::InvalidTag {
                    field: "SymWidth",
                    tag: other,
                });
            }
        };

        let raw_lens = reader.read_bytes(n_syms)?;
        let mut total_bytes = 0usize;
        let mut actual_max_len = 0u8;
        for &l in raw_lens {
            if l == 0 || l > max_len {
                return Err(CodecError::CorruptBlock {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            actual_max_len = actual_max_len.max(l);
            total_bytes += usize::from(l);
        }
        if actual_max_len != max_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases",
            });
        }

        let raw_bytes = reader.read_bytes(total_bytes)?;
        Ok(Some((width, n_syms, max_len, raw_lens, raw_bytes)))
    }

    /// Strictly validate and advance past a serialized dictionary in `reader` without allocating
    /// any heap buffers. Returns the number of symbols (`0..=4096`).
    pub(crate) fn skip_wire(reader: &mut WireReader<'_>) -> Result<usize, CodecError> {
        Ok(Self::parse_wire_slices(reader)?.map_or(0, |(_, n_syms, _, _, _)| n_syms))
    }

    /// Deserialize and strictly validate a dictionary from `reader`.
    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        let Some((width, n_syms, max_len, raw_lens, raw_bytes)) = Self::parse_wire_slices(reader)?
        else {
            return Ok(Self::empty());
        };
        let cap = sym_table_cap(width, n_syms);
        let mut lens_pad = vec![0u8; cap];
        lens_pad[..n_syms].copy_from_slice(raw_lens);
        let mut table16 = vec![[0u8; 16]; cap];
        let mut off = 0usize;
        for i in 0..n_syms {
            let l = usize::from(lens_pad[i]);
            table16[i][..l].copy_from_slice(&raw_bytes[off..off + l]);
            off += l;
        }

        Ok(Self {
            width,
            lens_pad,
            table16,
            n_syms,
            max_len,
        })
    }

    /// Validate a continuous per-row symbol stream (`offsets` holds token offsets) against every
    /// row's expected residual length `res_len(r)`, dictionary bounds, and canonical `U12` tail
    /// padding. Caller has already verified `payload.len() == self.payload_byte_len(total_tokens)`.
    pub(crate) fn validate_rows_stream(
        &self,
        payload: &[u8],
        offsets: &[u32],
        num_rows: usize,
        res_len: impl Fn(usize) -> usize,
    ) -> Result<(), CodecError> {
        let total_tokens = offsets[num_rows] as usize;
        if total_tokens > 0 && self.n_syms == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "Sym residual present with empty symbol dictionary",
            });
        }
        match self.width {
            SymWidth::U8 => {
                for r in 0..num_rows {
                    let expected = res_len(r);
                    let comp = &payload[offsets[r] as usize..offsets[r + 1] as usize];
                    if expected == 0 {
                        if !comp.is_empty() {
                            return Err(CodecError::CorruptBlock {
                                detail: "non-empty symbol payload for empty residual",
                            });
                        }
                        continue;
                    }
                    let mut decoded = 0u64;
                    for &c in comp {
                        let idx = usize::from(c);
                        if idx >= self.n_syms {
                            return Err(CodecError::CorruptBlock {
                                detail: "U8 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[idx]);
                    }
                    if decoded != expected as u64 {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                }
            }
            SymWidth::U12 => {
                if (total_tokens & 1) == 1 && (payload[payload.len() - 1] >> 4) != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "non-zero padding nibble after trailing U12 symbol code",
                    });
                }
                for r in 0..num_rows {
                    let expected = res_len(r);
                    let mut t = offsets[r] as usize;
                    let te = offsets[r + 1] as usize;
                    if expected == 0 {
                        if t != te {
                            return Err(CodecError::CorruptBlock {
                                detail: "non-empty symbol payload for empty residual",
                            });
                        }
                        continue;
                    }
                    let mut decoded = 0u64;
                    if t < te && (t & 1) != 0 {
                        let c = read_u12_token(payload, t);
                        if c >= self.n_syms {
                            return Err(CodecError::CorruptBlock {
                                detail: "U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[c]);
                        t += 1;
                    }
                    let mut b = (((t as u64) * 3) >> 1) as usize;
                    while t + 2 <= te {
                        let (c0, c1) =
                            unpack_u12_pair([payload[b], payload[b + 1], payload[b + 2]]);
                        if c0 >= self.n_syms || c1 >= self.n_syms {
                            return Err(CodecError::CorruptBlock {
                                detail: "U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[c0]) + u64::from(self.lens_pad[c1]);
                        b += 3;
                        t += 2;
                    }
                    if t < te {
                        let c = read_u12_token(payload, t);
                        if c >= self.n_syms {
                            return Err(CodecError::CorruptBlock {
                                detail: "trailing U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += u64::from(self.lens_pad[c]);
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
        // n_syms = 4097 (> 4096)
        let mut buf = (4097u16).to_le_bytes().to_vec();
        buf.extend_from_slice(&[0, 1]);
        let mut r = WireReader::new(&buf);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // max_len = 0 with n_syms = 1
        let mut r = WireReader::new(&[1, 0, 0, 0, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // max_len = 17 (> 16)
        let mut r = WireReader::new(&[1, 0, 0, 17, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // non-canonical max_len (claims 8, longest phrase is 1)
        let mut r = WireReader::new(&[1, 0, 0, 8, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases"
            })
        ));

        // symbol length = 0
        let mut r = WireReader::new(&[1, 0, 0, 8, 0]);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // invalid wtag = 2
        let mut r = WireReader::new(&[1, 0, 2, 8, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::InvalidTag { tag: 2, .. })
        ));

        // 1-symbol U12 dictionary allocates only the smallest power-of-two tier (16 entries).
        let mut r = WireReader::new(&[1, 0, 1, 1, 1, b'a']);
        let d = SymDict::read_wire(&mut r).expect("1-symbol U12 dict should parse");
        assert_eq!(d.width, SymWidth::U12);
        assert_eq!(d.table_cap(), 16);
        let mut r2 = WireReader::new(&[1, 0, 1, 1, 1, b'a']);
        assert_eq!(SymDict::skip_wire(&mut r2).expect("skip_wire"), 1);
    }

    #[test]
    fn seed_dictionary_wire_roundtrip_lazy_encoder_and_u12_universal_bytes() {
        // Build a rich ASCII corpus with 500+ distinct repeated 8-byte words so U12 wins cleanly.
        let words: Vec<String> = (0..600)
            .map(|w| {
                let mut s = String::with_capacity(8);
                let mut x = (w as u32).wrapping_mul(2_654_435_761) ^ 0x5A3C_1E7D;
                for _ in 0..8 {
                    let c = b'a' + (x % 26) as u8;
                    s.push(c as char);
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                }
                s
            })
            .collect();
        let rows: Vec<String> = (0..2048)
            .map(|i| {
                format!(
                    "{}/{}/{}/{}/{}/{}/{}/{}",
                    words[(i * 7) % words.len()],
                    words[(i * 13 + 3) % words.len()],
                    words[(i * 19 + 11) % words.len()],
                    words[(i * 29 + 17) % words.len()],
                    words[(i * 37 + 23) % words.len()],
                    words[(i * 43 + 31) % words.len()],
                    words[(i * 53 + 41) % words.len()],
                    words[(i * 61 + 47) % words.len()],
                )
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
        let seed = SeedDictionary::train(&refs, &CodecConfig::default());
        assert_eq!(seed.sym_width(), SymWidth::U12);

        // U12 seed must cover ALL 256 byte values even though training rows were pure ASCII.
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert!(seed.encoder().covers_all_bytes(&all_bytes));

        let wire = seed.to_bytes();
        assert_eq!(wire.len(), seed.compressed_bytes());
        let restored = SeedDictionary::from_bytes(&wire).expect("seed roundtrip should succeed");
        assert_eq!(restored.fingerprint(), seed.fingerprint());
        assert_eq!(restored.sym_count(), seed.sym_count());
        assert_eq!(restored.sym_width(), seed.sym_width());
        // Encoder must remain lazily uninitialized after `from_bytes` until requested.
        assert!(restored.encoder.get().is_none());
        assert!(restored.encoder().covers_all_bytes(&all_bytes));
        assert!(restored.encoder.get().is_some());
    }
}
