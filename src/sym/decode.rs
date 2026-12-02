//! Power-of-2 padded 16B fixed-stride `fearless_simd` & branchless random-access decoders
//! for `SymWidth::U8` and `SymWidth::U12`, plus strict validation for untrusted wire data.

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{SymDict, SymWidth};
use crate::config::CodecError;

impl SymDict {
    /// Validate that compressed `comp` contains only in-bounds symbol codes, decodes to exactly
    /// `expected_len` bytes, and has no trailing bytes or non-zero padding nibbles.
    pub(crate) fn validate_payload(
        &self,
        comp: &[u8],
        expected_len: usize,
    ) -> Result<(), CodecError> {
        if expected_len == 0 {
            return if comp.is_empty() {
                Ok(())
            } else {
                Err(CodecError::CorruptBlock {
                    detail: "non-empty symbol payload for empty residual",
                })
            };
        }
        if self.n_syms == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "Sym residual present with empty symbol dictionary",
            });
        }
        let mut decoded = 0usize;
        match self.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    if idx >= self.n_syms {
                        return Err(CodecError::CorruptBlock {
                            detail: "U8 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[idx]);
                }
            }
            SymWidth::U12 => {
                if comp.len() % 3 == 1 {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid byte length in U12 symbol payload",
                    });
                }
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let (b0, b1, b2) = (usize::from(ch[0]), usize::from(ch[1]), usize::from(ch[2]));
                    let c0 = b0 | ((b1 & 0x0F) << 8);
                    let c1 = (b1 >> 4) | (b2 << 4);
                    if c0 >= self.n_syms || c1 >= self.n_syms {
                        return Err(CodecError::CorruptBlock {
                            detail: "U12 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[c0]) + usize::from(self.lens[c1]);
                }
                if rem.len() == 2 {
                    if rem[1] >> 4 != 0 {
                        return Err(CodecError::CorruptBlock {
                            detail: "non-zero padding nibble after trailing U12 symbol code",
                        });
                    }
                    let c0 = usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8);
                    if c0 >= self.n_syms {
                        return Err(CodecError::CorruptBlock {
                            detail: "trailing U12 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[c0]);
                }
            }
        }
        if decoded != expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        Ok(())
    }

    /// Decode `comp` into `dst[..expected_len]` with full bounds checking (used during
    /// deserialization of compressed anchor tables).
    pub(crate) fn decode_checked(
        &self,
        comp: &[u8],
        expected_len: usize,
        dst: &mut [u8],
    ) -> Result<(), CodecError> {
        self.validate_payload(comp, expected_len)?;
        if expected_len == 0 {
            return Ok(());
        }
        let mut pos = 0usize;
        match self.width {
            SymWidth::U8 => self.finish_u8_safe(comp, dst, 0),
            SymWidth::U12 => {
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let (b0, b1, b2) = (usize::from(ch[0]), usize::from(ch[1]), usize::from(ch[2]));
                    let p0 = self.phrase(b0 | ((b1 & 0x0F) << 8));
                    dst[pos..pos + p0.len()].copy_from_slice(p0);
                    pos += p0.len();
                    let p1 = self.phrase((b1 >> 4) | (b2 << 4));
                    dst[pos..pos + p1.len()].copy_from_slice(p1);
                    pos += p1.len();
                }
                if rem.len() == 2 {
                    let p0 = self.phrase(usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8));
                    dst[pos..pos + p0.len()].copy_from_slice(p0);
                }
            }
        }
        Ok(())
    }

    /// Branchless single-row random-access decode into pre-allocated `dst`
    /// (caller ensures `dst.len() >= decoded_len + 16`). Zero branches inside the symbol loop.
    #[inline(always)]
    pub(crate) fn decode_ra_slice(&self, comp: &[u8], dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        match self.width {
            SymWidth::U8 => {
                let (tbl, lens) = self.tables_u8();
                for &c in comp {
                    let idx = usize::from(c);
                    dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                    pos += usize::from(lens[idx]);
                }
            }
            SymWidth::U12 => {
                let mask = self.cap_mask;
                let lens = &self.lens_pad;
                let tbl = &self.table16;
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let (c0, c1) = unpack_u12_pair(*ch, mask);
                    dst[pos..pos + 16].copy_from_slice(&tbl[c0]);
                    pos += usize::from(lens[c0]);
                    dst[pos..pos + 16].copy_from_slice(&tbl[c1]);
                    pos += usize::from(lens[c1]);
                }
                if rem.len() >= 2 {
                    let c0 = unpack_u12_single(rem[0], rem[1], mask);
                    dst[pos..pos + 16].copy_from_slice(&tbl[c0]);
                    pos += usize::from(lens[c0]);
                }
            }
        }
        pos
    }

    /// Single-stream `Sym8` SIMD decode into `dst` (caller ensures `dst` has >= 16B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u8_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let (tbl, lens) = self.tables_u8();
        let mut pos = 0usize;
        for &c in comp {
            let idx = usize::from(c);
            u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[idx]);
        }
        pos
    }

    /// Single-stream `Sym12` SIMD decode into `dst` (caller ensures `dst` has >= 16B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u12_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mask = self.cap_mask;
        let lens = &self.lens_pad;
        let tbl = &self.table16;
        let mut pos = 0usize;
        let (triples, rem) = comp.as_chunks::<3>();
        for ch in triples {
            let (c0, c1) = unpack_u12_pair(*ch, mask);
            u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c0]);
            u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c1]);
        }
        if rem.len() >= 2 {
            let c0 = unpack_u12_single(rem[0], rem[1], mask);
            u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c0]);
        }
        pos
    }

    /// 4-quarter zero-bounds-check `fearless_simd` decoder for `Sym8`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn decode_4quarter_u8<S: Simd>(
        &self,
        simd: S,
        c0: &[u8],
        q0: &mut [u8],
        c1: &[u8],
        q1: &mut [u8],
        c2: &[u8],
        q2: &mut [u8],
        c3: &[u8],
        q3: &mut [u8],
    ) {
        let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        if q0.len() >= 16 && q1.len() >= 16 && q2.len() >= 16 && q3.len() >= 16 {
            let (tbl, lens) = self.tables_u8();
            let (lim0, lim1, lim2, lim3) =
                (q0.len() - 16, q1.len() - 16, q2.len() - 16, q3.len() - 16);
            while i0 < c0.len()
                && i1 < c1.len()
                && i2 < c2.len()
                && i3 < c3.len()
                && p0 <= lim0
                && p1 <= lim1
                && p2 <= lim2
                && p3 <= lim3
            {
                let (x0, x1, x2, x3) = (
                    usize::from(c0[i0]),
                    usize::from(c1[i1]),
                    usize::from(c2[i2]),
                    usize::from(c3[i3]),
                );
                u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                p0 += usize::from(lens[x0]);
                p1 += usize::from(lens[x1]);
                p2 += usize::from(lens[x2]);
                p3 += usize::from(lens[x3]);
                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
        }
        self.finish_u8_safe(&c0[i0..], q0, p0);
        self.finish_u8_safe(&c1[i1..], q1, p1);
        self.finish_u8_safe(&c2[i2..], q2, p2);
        self.finish_u8_safe(&c3[i3..], q3, p3);
    }

    #[inline(always)]
    pub(crate) fn finish_u8_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for &c in comp {
            let phrase = self.phrase(usize::from(c));
            dst[pos..pos + phrase.len()].copy_from_slice(phrase);
            pos += phrase.len();
        }
    }
}

/// Unpack a 3-byte little-endian 12-bit pair `(c0, c1)` masked by `cap_mask`.
#[inline(always)]
pub(crate) fn unpack_u12_pair(ch: [u8; 3], cap_mask: usize) -> (usize, usize) {
    let (b0, b1, b2) = (usize::from(ch[0]), usize::from(ch[1]), usize::from(ch[2]));
    let c0 = (b0 | ((b1 & 0x0F) << 8)) & cap_mask;
    let c1 = ((b1 >> 4) | (b2 << 4)) & cap_mask;
    (c0, c1)
}

/// Unpack a single trailing 12-bit code from 2 bytes, masked by `cap_mask`.
#[inline(always)]
pub(crate) fn unpack_u12_single(b0: u8, b1: u8, cap_mask: usize) -> usize {
    (usize::from(b0) | ((usize::from(b1) & 0x0F) << 8)) & cap_mask
}
