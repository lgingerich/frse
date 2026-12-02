//! Power-of-2 padded fixed-stride `fearless_simd` & branchless random-access decoders,
//! plus bounded validation helpers for untrusted wire deserialization.

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use super::{SymDict, SymWidth};
use crate::config::CodecError;

impl SymDict {
    /// Validate that compressed `comp` contains only in-bounds symbol codes, decodes to exactly
    /// `expected_len` bytes, and has no trailing bytes or non-zero padding bits. Used by
    /// `VectraBlock::from_bytes` to guarantee panic-free subsequent SIMD decoding and queries on
    /// untrusted wire data.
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
            SymWidth::U16 => {
                if !comp.len().is_multiple_of(2) {
                    return Err(CodecError::CorruptBlock {
                        detail: "odd byte length in U16 symbol payload",
                    });
                }
                for pair in comp.as_chunks::<2>().0 {
                    let idx = usize::from(u16::from_le_bytes(*pair));
                    if idx >= self.n_syms {
                        return Err(CodecError::CorruptBlock {
                            detail: "U16 symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[idx]);
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                if comp.len() % 3 == 1 {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid byte length in U12 symbol payload",
                    });
                }
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let b0 = usize::from(ch[0]);
                    let b1 = usize::from(ch[1]);
                    let b2 = usize::from(ch[2]);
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
            SymWidth::BitPacked { bit_width } => {
                let bw = usize::from(bit_width);
                let mask = (1u64 << bw) - 1;
                let mut bi = 0usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                while decoded < expected_len {
                    while bits < bw {
                        if bi >= comp.len() {
                            return Err(CodecError::CorruptBlock {
                                detail: "truncated BitPacked symbol payload",
                            });
                        }
                        bit_buf |= u64::from(comp[bi]) << bits;
                        bits += 8;
                        bi += 1;
                    }
                    let idx = (bit_buf & mask) as usize;
                    bit_buf >>= bw;
                    bits -= bw;
                    if idx >= self.n_syms {
                        return Err(CodecError::CorruptBlock {
                            detail: "BitPacked symbol code out of dictionary bounds",
                        });
                    }
                    decoded += usize::from(self.lens[idx]);
                }
                if bi != comp.len() || bit_buf != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "trailing bytes or non-zero padding bits in BitPacked symbol payload",
                    });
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
            SymWidth::U8 => {
                for &c in comp {
                    let phrase = self.phrase(usize::from(c));
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let phrase = self.phrase(usize::from(u16::from_le_bytes(*pair)));
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let b0 = usize::from(ch[0]);
                    let b1 = usize::from(ch[1]);
                    let b2 = usize::from(ch[2]);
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
            SymWidth::BitPacked { bit_width } => {
                let bw = usize::from(bit_width);
                let mask = (1u64 << bw) - 1;
                let mut bi = 0usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                while pos < expected_len {
                    while bits < bw && bi < comp.len() {
                        bit_buf |= u64::from(comp[bi]) << bits;
                        bits += 8;
                        bi += 1;
                    }
                    let idx = (bit_buf & mask) as usize;
                    bit_buf >>= bw;
                    bits -= bw;
                    let phrase = self.phrase(idx);
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                }
            }
        }
        Ok(())
    }

    /// Branchless single-row random-access decode into pre-allocated `dst`
    /// (caller ensures `dst.len() >= rlen + 32`). Zero branches inside the symbol loop.
    /// For `U8`, `U12`, `U16`, `comp` is self-delimited so `rlen` is unused.
    #[inline(always)]
    pub(crate) fn decode_ra_slice(&self, comp: &[u8], rlen: usize, dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        match self.width {
            SymWidth::U8 => {
                if let Ok(lens) = <&[u8; 256]>::try_from(&self.lens_pad[..256]) {
                    if self.is_stride16() {
                        if let Ok(tbl) = <&[[u8; 16]; 256]>::try_from(&self.table16[..256]) {
                            for &c in comp {
                                let idx = usize::from(c);
                                dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                                pos += usize::from(lens[idx]);
                            }
                            return pos;
                        }
                    } else if let Ok(tbl) = <&[[u8; 32]; 256]>::try_from(&self.table32[..256]) {
                        for &c in comp {
                            let idx = usize::from(c);
                            dst[pos..pos + 32].copy_from_slice(&tbl[idx]);
                            pos += usize::from(lens[idx]);
                        }
                        return pos;
                    }
                }
            }
            SymWidth::U16 => {
                let mask = self.cap_mask;
                let lens = &self.lens_pad;
                if self.is_stride16() {
                    let tbl = &self.table16;
                    for pair in comp.as_chunks::<2>().0 {
                        let idx = (u16::from_le_bytes(*pair) as usize) & mask;
                        dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                } else {
                    let tbl = &self.table32;
                    for pair in comp.as_chunks::<2>().0 {
                        let idx = (u16::from_le_bytes(*pair) as usize) & mask;
                        dst[pos..pos + 32].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                let mask = self.cap_mask;
                let lens = &self.lens_pad;
                let (triples, rem) = comp.as_chunks::<3>();
                if self.is_stride16() {
                    let tbl = &self.table16;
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
                } else {
                    let tbl = &self.table32;
                    for ch in triples {
                        let (c0, c1) = unpack_u12_pair(*ch, mask);
                        dst[pos..pos + 32].copy_from_slice(&tbl[c0]);
                        pos += usize::from(lens[c0]);
                        dst[pos..pos + 32].copy_from_slice(&tbl[c1]);
                        pos += usize::from(lens[c1]);
                    }
                    if rem.len() >= 2 {
                        let c0 = unpack_u12_single(rem[0], rem[1], mask);
                        dst[pos..pos + 32].copy_from_slice(&tbl[c0]);
                        pos += usize::from(lens[c0]);
                    }
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let cap_mask = self.cap_mask;
                let lens = &self.lens_pad;
                let bw = usize::from(bit_width);
                let bmask = (1u64 << bw) - 1;
                let mut bi = 0usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                if self.is_stride16() {
                    let tbl = &self.table16;
                    while pos < rlen {
                        while bits < bw && bi < comp.len() {
                            bit_buf |= u64::from(comp[bi]) << bits;
                            bits += 8;
                            bi += 1;
                        }
                        let idx = ((bit_buf & bmask) as usize) & cap_mask;
                        bit_buf >>= bw;
                        bits -= bw;
                        dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                } else {
                    let tbl = &self.table32;
                    while pos < rlen {
                        while bits < bw && bi < comp.len() {
                            bit_buf |= u64::from(comp[bi]) << bits;
                            bits += 8;
                            bi += 1;
                        }
                        let idx = ((bit_buf & bmask) as usize) & cap_mask;
                        bit_buf >>= bw;
                        bits -= bw;
                        dst[pos..pos + 32].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                }
            }
        }
        pos
    }

    /// Single-stream `Sym8` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u8_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        let Ok(lens): Result<&[u8; 256], _> = self.lens_pad[..256].try_into() else {
            return 0;
        };
        if self.is_stride16() {
            let Ok(tbl): Result<&[[u8; 16]; 256], _> = self.table16[..256].try_into() else {
                return 0;
            };
            for &c in comp {
                let idx = usize::from(c);
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let Ok(tbl): Result<&[[u8; 32]; 256], _> = self.table32[..256].try_into() else {
                return 0;
            };
            for &c in comp {
                let idx = usize::from(c);
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// Single-stream `Sym16Wide` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u16_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mask = self.cap_mask;
        let lens = &self.lens_pad;
        let mut pos = 0usize;
        if self.is_stride16() {
            let tbl = &self.table16;
            for pair in comp.as_chunks::<2>().0 {
                let idx = (u16::from_le_bytes(*pair) as usize) & mask;
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let tbl = &self.table32;
            for pair in comp.as_chunks::<2>().0 {
                let idx = (u16::from_le_bytes(*pair) as usize) & mask;
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// Single-stream `BitPacked` SIMD decode into `dst` (branchless 3B->2-code path for `bit_width == 12`).
    #[inline(always)]
    pub(crate) fn decode_bitpacked_single<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        bit_width: u8,
        decoded_len: usize,
        dst: &mut [u8],
    ) -> usize {
        if bit_width == 12 {
            let cap_mask = self.cap_mask;
            let lens = &self.lens_pad;
            let mut pos = 0usize;
            let (triples, rem) = comp.as_chunks::<3>();
            if self.is_stride16() {
                let tbl = &self.table16;
                for ch in triples {
                    let (c0, c1) = unpack_u12_pair(*ch, cap_mask);
                    u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c0]);
                    u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c1]);
                }
                if rem.len() >= 2 {
                    let c0 = unpack_u12_single(rem[0], rem[1], cap_mask);
                    u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c0]);
                }
            } else {
                let tbl = &self.table32;
                for ch in triples {
                    let (c0, c1) = unpack_u12_pair(*ch, cap_mask);
                    u8x32::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 32]);
                    pos += usize::from(lens[c0]);
                    u8x32::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 32]);
                    pos += usize::from(lens[c1]);
                }
                if rem.len() >= 2 {
                    let c0 = unpack_u12_single(rem[0], rem[1], cap_mask);
                    u8x32::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 32]);
                    pos += usize::from(lens[c0]);
                }
            }
            return pos;
        }

        let cap_mask = self.cap_mask;
        let lens = &self.lens_pad;
        let bw = usize::from(bit_width);
        let mask = (1u64 << bw) - 1;
        let mut pos = 0usize;
        let mut bi = 0usize;
        let mut bit_buf = 0u64;
        let mut bits = 0usize;
        if self.is_stride16() {
            let tbl = &self.table16;
            while pos < decoded_len {
                while bits < bw && bi < comp.len() {
                    bit_buf |= u64::from(comp[bi]) << bits;
                    bits += 8;
                    bi += 1;
                }
                let idx = ((bit_buf & mask) as usize) & cap_mask;
                bit_buf >>= bw;
                bits -= bw;
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let tbl = &self.table32;
            while pos < decoded_len {
                while bits < bw && bi < comp.len() {
                    bit_buf |= u64::from(comp[bi]) << bits;
                    bits += 8;
                    bi += 1;
                }
                let idx = ((bit_buf & mask) as usize) & cap_mask;
                bit_buf >>= bw;
                bits -= bw;
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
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

        if q0.len() >= 32 && q1.len() >= 32 && q2.len() >= 32 && q3.len() >= 32 {
            let lim0 = q0.len() - 32;
            let lim1 = q1.len() - 32;
            let lim2 = q2.len() - 32;
            let lim3 = q3.len() - 32;
            if let Ok(lens) = <&[u8; 256]>::try_from(&self.lens_pad[..256]) {
                if self.is_stride16() {
                    if let Ok(tbl) = <&[[u8; 16]; 256]>::try_from(&self.table16[..256]) {
                        while i0 < c0.len()
                            && i1 < c1.len()
                            && i2 < c2.len()
                            && i3 < c3.len()
                            && p0 <= lim0
                            && p1 <= lim1
                            && p2 <= lim2
                            && p3 <= lim3
                        {
                            let x0 = usize::from(c0[i0]);
                            let x1 = usize::from(c1[i1]);
                            let x2 = usize::from(c2[i2]);
                            let x3 = usize::from(c3[i3]);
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
                } else if let Ok(tbl) = <&[[u8; 32]; 256]>::try_from(&self.table32[..256]) {
                    while i0 < c0.len()
                        && i1 < c1.len()
                        && i2 < c2.len()
                        && i3 < c3.len()
                        && p0 <= lim0
                        && p1 <= lim1
                        && p2 <= lim2
                        && p3 <= lim3
                    {
                        let x0 = usize::from(c0[i0]);
                        let x1 = usize::from(c1[i1]);
                        let x2 = usize::from(c2[i2]);
                        let x3 = usize::from(c3[i3]);
                        u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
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
            }
        }
        self.finish_u8_safe(&c0[i0..], q0, p0);
        self.finish_u8_safe(&c1[i1..], q1, p1);
        self.finish_u8_safe(&c2[i2..], q2, p2);
        self.finish_u8_safe(&c3[i3..], q3, p3);
    }

    /// 4-quarter zero-bounds-check `fearless_simd` decoder for `Sym16Wide`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn decode_4quarter_u16<S: Simd>(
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

        if q0.len() >= 32 && q1.len() >= 32 && q2.len() >= 32 && q3.len() >= 32 {
            let lim0 = q0.len() - 32;
            let lim1 = q1.len() - 32;
            let lim2 = q2.len() - 32;
            let lim3 = q3.len() - 32;
            let mask = self.cap_mask;
            let lens = &self.lens_pad;

            if self.is_stride16() {
                let tbl = &self.table16;
                while i0 + 1 < c0.len()
                    && i1 + 1 < c1.len()
                    && i2 + 1 < c2.len()
                    && i3 + 1 < c3.len()
                    && p0 <= lim0
                    && p1 <= lim1
                    && p2 <= lim2
                    && p3 <= lim3
                {
                    let x0 = (u16::from_le_bytes([c0[i0], c0[i0 + 1]]) as usize) & mask;
                    let x1 = (u16::from_le_bytes([c1[i1], c1[i1 + 1]]) as usize) & mask;
                    let x2 = (u16::from_le_bytes([c2[i2], c2[i2 + 1]]) as usize) & mask;
                    let x3 = (u16::from_le_bytes([c3[i3], c3[i3 + 1]]) as usize) & mask;
                    u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                    u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                    u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                    u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                    p0 += usize::from(lens[x0]);
                    p1 += usize::from(lens[x1]);
                    p2 += usize::from(lens[x2]);
                    p3 += usize::from(lens[x3]);
                    i0 += 2;
                    i1 += 2;
                    i2 += 2;
                    i3 += 2;
                }
            } else {
                let tbl = &self.table32;
                while i0 + 1 < c0.len()
                    && i1 + 1 < c1.len()
                    && i2 + 1 < c2.len()
                    && i3 + 1 < c3.len()
                    && p0 <= lim0
                    && p1 <= lim1
                    && p2 <= lim2
                    && p3 <= lim3
                {
                    let x0 = (u16::from_le_bytes([c0[i0], c0[i0 + 1]]) as usize) & mask;
                    let x1 = (u16::from_le_bytes([c1[i1], c1[i1 + 1]]) as usize) & mask;
                    let x2 = (u16::from_le_bytes([c2[i2], c2[i2 + 1]]) as usize) & mask;
                    let x3 = (u16::from_le_bytes([c3[i3], c3[i3 + 1]]) as usize) & mask;
                    u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                    u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                    u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                    u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                    p0 += usize::from(lens[x0]);
                    p1 += usize::from(lens[x1]);
                    p2 += usize::from(lens[x2]);
                    p3 += usize::from(lens[x3]);
                    i0 += 2;
                    i1 += 2;
                    i2 += 2;
                    i3 += 2;
                }
            }
        }
        self.finish_u16_safe(&c0[i0..], q0, p0);
        self.finish_u16_safe(&c1[i1..], q1, p1);
        self.finish_u16_safe(&c2[i2..], q2, p2);
        self.finish_u16_safe(&c3[i3..], q3, p3);
    }

    #[inline(always)]
    pub(crate) fn finish_u8_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for &c in comp {
            let phrase = self.phrase(usize::from(c));
            dst[pos..pos + phrase.len()].copy_from_slice(phrase);
            pos += phrase.len();
        }
    }

    #[inline(always)]
    pub(crate) fn finish_u16_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for pair in comp.as_chunks::<2>().0 {
            let phrase = self.phrase(usize::from(u16::from_le_bytes(*pair)));
            dst[pos..pos + phrase.len()].copy_from_slice(phrase);
            pos += phrase.len();
        }
    }
}

/// Unpack a 3-byte little-endian 12-bit pair `(c0, c1)` masked by `cap_mask`.
#[inline(always)]
pub(crate) fn unpack_u12_pair(ch: [u8; 3], cap_mask: usize) -> (usize, usize) {
    let b0 = usize::from(ch[0]);
    let b1 = usize::from(ch[1]);
    let b2 = usize::from(ch[2]);
    let c0 = (b0 | ((b1 & 0x0F) << 8)) & cap_mask;
    let c1 = ((b1 >> 4) | (b2 << 4)) & cap_mask;
    (c0, c1)
}

/// Unpack a single trailing 12-bit code from 2 bytes, masked by `cap_mask`.
#[inline(always)]
pub(crate) fn unpack_u12_single(b0: u8, b1: u8, cap_mask: usize) -> usize {
    (usize::from(b0) | ((usize::from(b1) & 0x0F) << 8)) & cap_mask
}
