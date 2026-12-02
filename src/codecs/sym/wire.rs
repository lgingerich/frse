//! `SymDict` and `SeedDictionary` wire serialization, deserialization, and strict token-stream
//! validation for untrusted inputs.

use std::sync::Arc;

use super::decode::{read_u12_token, unpack_u12_pair};
use super::encode::SymEncoder;
use super::errors::SymError;
use super::{MAX_PHRASE_LEN, MAX_SYMS, SeedDictionary, SymDict, SymWidth, build_padded_tables};
use crate::errors::CodecError;
use crate::util::bytes::fnv1a_64;
use crate::util::errors::WireError;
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
    /// # Errors
    /// Returns [`CodecError`] on invalid magic, truncated data, corrupt symbol tables, or
    /// unexpected trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        Self::read_seed_wire(bytes).map_err(CodecError::from)
    }

    fn read_seed_wire(bytes: &[u8]) -> Result<Self, SymError> {
        if bytes.len() < 4 || &bytes[..4] != SEED_MAGIC {
            return Err(SymError::InvalidHeader);
        }
        let mut reader = WireReader::new(bytes);
        let _magic = reader.read_array::<4>()?;
        let dict = SymDict::read_wire(&mut reader)?;
        reader.finish()?;
        let fingerprint = dict.fingerprint();
        let encoder = SymEncoder::from_dict(&dict);
        Ok(Self {
            dict: Arc::new(dict),
            encoder: Arc::new(encoder),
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
    pub(crate) fn checked_payload_byte_len(&self, total_tokens: usize) -> Result<usize, SymError> {
        match self.width {
            SymWidth::U8 => Ok(total_tokens),
            SymWidth::U12 => {
                let bytes = (total_tokens as u64)
                    .checked_mul(3)
                    .map(|n| n.div_ceil(2))
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or(SymError::Corrupt {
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

    /// Deterministic 64-bit FNV-1a fingerprint over the canonical wire representation.
    #[must_use]
    pub(crate) fn fingerprint(&self) -> u64 {
        let mut buf = Vec::with_capacity(self.wire_bytes());
        self.write_wire(&mut buf);
        fnv1a_64(&buf)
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
        out.extend_bytes(&self.lens[..self.n_syms]);
        let raw_len = self.bytes.len().saturating_sub(32);
        out.extend_bytes(&self.bytes[..raw_len]);
    }

    /// Deserialize and strictly validate a dictionary from `reader`.
    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, SymError> {
        let n_syms = usize::from(reader.read_u16_le()?);
        if n_syms == 0 {
            return Ok(Self::empty());
        }
        if n_syms > MAX_SYMS {
            return Err(SymError::Corrupt {
                detail: "symbol dictionary exceeds 4096 entries",
            });
        }
        let wtag = reader.read_u8()?;
        let max_len = reader.read_u8()?;
        if max_len == 0 || max_len > MAX_PHRASE_LEN {
            return Err(SymError::Corrupt {
                detail: "symbol dictionary max_len out of 1..=16 range",
            });
        }
        let width = match wtag {
            0 => {
                if n_syms > 256 {
                    return Err(SymError::Corrupt {
                        detail: "SymWidth::U8 dictionary exceeds 256 symbols",
                    });
                }
                SymWidth::U8
            }
            1 => SymWidth::U12,
            other => {
                return Err(SymError::Wire(WireError::InvalidTag {
                    field: "SymWidth",
                    tag: other,
                }));
            }
        };

        let lens = reader.read_bytes(n_syms)?.to_vec();
        let mut offsets = Vec::with_capacity(n_syms);
        let mut total_bytes = 0usize;
        for &l in &lens {
            if l == 0 || l > max_len {
                return Err(SymError::Corrupt {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            offsets.push(total_bytes as u32);
            total_bytes += usize::from(l);
        }

        let raw_bytes = reader.read_bytes(total_bytes)?;
        let mut bytes = Vec::with_capacity(total_bytes + 32);
        bytes.extend_from_slice(raw_bytes);
        bytes.resize(total_bytes + 32, 0);

        let (lens_pad, table16) = build_padded_tables(width, &bytes, &offsets, &lens);
        Ok(Self {
            width,
            bytes,
            offsets,
            lens,
            lens_pad,
            table16,
            n_syms,
            max_len,
        })
    }

    /// Validate that a single contiguous compressed slice `comp` contains only in-bounds symbol
    /// codes, decodes to exactly `expected_len` bytes, and has no trailing bytes or non-zero
    /// padding nibbles (used for compressed `AnchorTable` payloads).
    pub(crate) fn validate_payload(
        &self,
        comp: &[u8],
        expected_len: usize,
    ) -> Result<(), SymError> {
        if expected_len == 0 {
            return if comp.is_empty() {
                Ok(())
            } else {
                Err(SymError::Corrupt {
                    detail: "non-empty symbol payload for empty residual",
                })
            };
        }
        if self.n_syms == 0 {
            return Err(SymError::Corrupt {
                detail: "Sym residual present with empty symbol dictionary",
            });
        }
        let mut decoded = 0usize;
        match self.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    if idx >= self.n_syms {
                        return Err(SymError::Corrupt {
                            detail: "U8 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[idx]);
                }
            }
            SymWidth::U12 => {
                if comp.len() % 3 == 1 {
                    return Err(SymError::Corrupt {
                        detail: "invalid byte length in U12 symbol payload",
                    });
                }
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let (c0, c1) = unpack_u12_pair(*ch);
                    if c0 >= self.n_syms || c1 >= self.n_syms {
                        return Err(SymError::Corrupt {
                            detail: "U12 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[c0]) + usize::from(self.lens[c1]);
                }
                if rem.len() == 2 {
                    if rem[1] >> 4 != 0 {
                        return Err(SymError::Corrupt {
                            detail: "non-zero padding nibble after trailing U12 symbol code",
                        });
                    }
                    let c0 = usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8);
                    if c0 >= self.n_syms {
                        return Err(SymError::Corrupt {
                            detail: "trailing U12 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[c0]);
                }
            }
        }
        if decoded != expected_len {
            return Err(SymError::Corrupt {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        Ok(())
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
    ) -> Result<(), SymError> {
        let total_tokens = offsets[num_rows] as usize;
        if total_tokens > 0 && self.n_syms == 0 {
            return Err(SymError::Corrupt {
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
                            return Err(SymError::Corrupt {
                                detail: "non-empty symbol payload for empty residual",
                            });
                        }
                        continue;
                    }
                    let mut decoded = 0usize;
                    for &c in comp {
                        let idx = usize::from(c);
                        if idx >= self.n_syms {
                            return Err(SymError::Corrupt {
                                detail: "U8 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += usize::from(self.lens[idx]);
                    }
                    if decoded != expected {
                        return Err(SymError::Corrupt {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                }
            }
            SymWidth::U12 => {
                if (total_tokens & 1) == 1 && (payload[payload.len() - 1] >> 4) != 0 {
                    return Err(SymError::Corrupt {
                        detail: "non-zero padding nibble after trailing U12 symbol code",
                    });
                }
                for r in 0..num_rows {
                    let expected = res_len(r);
                    let mut t = offsets[r] as usize;
                    let te = offsets[r + 1] as usize;
                    if expected == 0 {
                        if t != te {
                            return Err(SymError::Corrupt {
                                detail: "non-empty symbol payload for empty residual",
                            });
                        }
                        continue;
                    }
                    let mut decoded = 0usize;
                    if t < te && (t & 1) != 0 {
                        let c = read_u12_token(payload, t);
                        if c >= self.n_syms {
                            return Err(SymError::Corrupt {
                                detail: "U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += usize::from(self.lens[c]);
                        t += 1;
                    }
                    let mut b = (t * 3) >> 1;
                    while t + 2 <= te {
                        let (c0, c1) =
                            unpack_u12_pair([payload[b], payload[b + 1], payload[b + 2]]);
                        if c0 >= self.n_syms || c1 >= self.n_syms {
                            return Err(SymError::Corrupt {
                                detail: "U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += usize::from(self.lens[c0]) + usize::from(self.lens[c1]);
                        b += 3;
                        t += 2;
                    }
                    if t < te {
                        let c = read_u12_token(payload, t);
                        if c >= self.n_syms {
                            return Err(SymError::Corrupt {
                                detail: "trailing U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += usize::from(self.lens[c]);
                    }
                    if decoded != expected {
                        return Err(SymError::Corrupt {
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
            Err(SymError::Corrupt { .. })
        ));

        // max_len = 0 with n_syms = 1
        let mut r = WireReader::new(&[1, 0, 0, 0, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(SymError::Corrupt { .. })
        ));

        // max_len = 17 (> 16)
        let mut r = WireReader::new(&[1, 0, 0, 17, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(SymError::Corrupt { .. })
        ));

        // symbol length = 0
        let mut r = WireReader::new(&[1, 0, 0, 8, 0]);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(SymError::Corrupt { .. })
        ));

        // invalid wtag = 2
        let mut r = WireReader::new(&[1, 0, 2, 8, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(SymError::Wire(WireError::InvalidTag { tag: 2, .. }))
        ));
    }

    #[test]
    fn seed_dictionary_wire_roundtrip_and_fingerprint() {
        let rows: Vec<&[u8]> = vec![
            b"https://example.com/api/v1/users/1001",
            b"https://example.com/api/v1/users/1002",
            b"https://example.com/api/v1/orders/2001",
            b"https://example.com/api/v1/orders/2002",
        ];
        let seed = SeedDictionary::train(&rows, &CodecConfig::default());
        let wire = seed.to_bytes();
        assert_eq!(wire.len(), seed.compressed_bytes());
        let restored = SeedDictionary::from_bytes(&wire).expect("seed roundtrip should succeed");
        assert_eq!(restored.fingerprint(), seed.fingerprint());
        assert_eq!(restored.sym_count(), seed.sym_count());
        assert_eq!(restored.sym_width(), seed.sym_width());
    }
}
