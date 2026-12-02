//! Fixed-size 16B-stride `fearless_simd` & branchless random-access decoders for `SymWidth::U8`
//! and continuous bit-packed `SymWidth::U12`, plus strict validation for untrusted wire data.

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{SymDict, SymWidth};
use crate::config::CodecError;

impl SymDict {
    /// Validate that a single contiguous compressed slice `comp` contains only in-bounds symbol
    /// codes, decodes to exactly `expected_len` bytes, and has no trailing bytes or non-zero
    /// padding nibbles (used for compressed `AnchorTable` payloads).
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
                    let (c0, c1) = unpack_u12_pair(*ch);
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
                    let mut decoded = 0usize;
                    for &c in comp {
                        let idx = usize::from(c);
                        if idx >= self.n_syms {
                            return Err(CodecError::CorruptBlock {
                                detail: "U8 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += usize::from(self.lens[idx]);
                    }
                    if decoded != expected {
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
                    let mut decoded = 0usize;
                    if t < te && (t & 1) != 0 {
                        let c = read_u12_token(payload, t);
                        if c >= self.n_syms {
                            return Err(CodecError::CorruptBlock {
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
                            return Err(CodecError::CorruptBlock {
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
                            return Err(CodecError::CorruptBlock {
                                detail: "trailing U12 symbol code out of dictionary bounds",
                            });
                        }
                        decoded += usize::from(self.lens[c]);
                    }
                    if decoded != expected {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Decode a contiguous slice `comp` into `dst[..expected_len]` with full bounds checking
    /// (used during deserialization of compressed anchor tables).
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
                    let (c0, c1) = unpack_u12_pair(*ch);
                    let p0 = self.phrase(c0);
                    dst[pos..pos + p0.len()].copy_from_slice(p0);
                    pos += p0.len();
                    let p1 = self.phrase(c1);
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

    /// Branchless single-row random-access decode of token range `[ts..te)` directly into
    /// pre-allocated `dst` (caller ensures `dst.len() >= decoded_len + 16` and `payload` has
    /// `+32B` tail padding). Zero table bounds checks and zero parity branches.
    #[inline(always)]
    pub(crate) fn decode_ra_tokens(
        &self,
        payload: &[u8],
        ts: usize,
        te: usize,
        dst: &mut [u8],
    ) -> usize {
        match self.width {
            SymWidth::U8 => {
                let (tbl, lens) = self.tables_u8();
                let mut pos = 0usize;
                for &c in &payload[ts..te] {
                    let idx = usize::from(c);
                    dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                    pos += usize::from(lens[idx]);
                }
                pos
            }
            SymWidth::U12 => self.decode_ra_u12(payload, ts, te, dst),
        }
    }

    #[inline]
    fn decode_ra_u12(&self, payload: &[u8], ts: usize, te: usize, dst: &mut [u8]) -> usize {
        let (tbl, lens) = self.tables_u12();
        let mut t = ts;
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        let mut pos = 0usize;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
            && let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>())
        {
            let w = u64::from_le_bytes(*chunk) >> sh;
            let c0 = (w & 0xFFF) as usize;
            let c1 = ((w >> 12) & 0xFFF) as usize;
            let c2 = ((w >> 24) & 0xFFF) as usize;
            let c3 = ((w >> 36) & 0xFFF) as usize;
            win[0..16].copy_from_slice(&tbl[c0]);
            let mut lp = usize::from(lens[c0] & 31);
            win[lp..lp + 16].copy_from_slice(&tbl[c1]);
            lp += usize::from(lens[c1] & 31);
            win[lp..lp + 16].copy_from_slice(&tbl[c2]);
            lp += usize::from(lens[c2] & 31);
            win[lp..lp + 16].copy_from_slice(&tbl[c3]);
            pos += lp + usize::from(lens[c3] & 31);
            b += 6;
            t += 4;
        }
        while t + 2 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
            && let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<48>())
        {
            let w = u32::from_le_bytes(*chunk) >> sh;
            let c0 = (w & 0xFFF) as usize;
            let c1 = ((w >> 12) & 0xFFF) as usize;
            win[0..16].copy_from_slice(&tbl[c0]);
            let lp = usize::from(lens[c0] & 31);
            win[lp..lp + 16].copy_from_slice(&tbl[c1]);
            pos += lp + usize::from(lens[c1] & 31);
            b += 3;
            t += 2;
        }
        while t < te {
            let c = read_u12_token(payload, t);
            dst[pos..pos + 16].copy_from_slice(&tbl[c]);
            pos += usize::from(lens[c]);
            t += 1;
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

    /// Single-stream `Sym12` SIMD decode of token range `[ts..te)` into `dst` (caller ensures
    /// `dst` has >= 16B tail padding and `payload` has +32B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u12_tokens_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        ts: usize,
        te: usize,
        dst: &mut [u8],
    ) -> usize {
        let (tbl, lens) = self.tables_u12();
        let mut t = ts;
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        let mut pos = 0usize;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
        {
            let w = u64::from_le_bytes(*chunk) >> sh;
            let c0 = (w & 0xFFF) as usize;
            let c1 = ((w >> 12) & 0xFFF) as usize;
            let c2 = ((w >> 24) & 0xFFF) as usize;
            let c3 = ((w >> 36) & 0xFFF) as usize;
            if let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>()) {
                let mut lp = 0usize;
                u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut win[0..16]);
                lp += usize::from(lens[c0] & 31);
                u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut win[lp..lp + 16]);
                lp += usize::from(lens[c1] & 31);
                u8x16::from_slice(simd, &tbl[c2]).store_slice(&mut win[lp..lp + 16]);
                lp += usize::from(lens[c2] & 31);
                u8x16::from_slice(simd, &tbl[c3]).store_slice(&mut win[lp..lp + 16]);
                lp += usize::from(lens[c3] & 31);
                pos += lp;
            } else {
                u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[c0]);
                u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[c1]);
                u8x16::from_slice(simd, &tbl[c2]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[c2]);
                u8x16::from_slice(simd, &tbl[c3]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[c3]);
            }
            b += 6;
            t += 4;
        }
        while t + 2 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
        {
            let w = u32::from_le_bytes(*chunk) >> sh;
            let c0 = (w & 0xFFF) as usize;
            let c1 = ((w >> 12) & 0xFFF) as usize;
            u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c0]);
            u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c1]);
            b += 3;
            t += 2;
        }
        while t < te {
            let c = read_u12_token(payload, t);
            u8x16::from_slice(simd, &tbl[c]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c]);
            t += 1;
        }
        pos
    }

    /// 4-quarter batched zero-bounds-check `fearless_simd` decoder for `Sym8`.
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
        let (tbl, lens) = self.tables_u8();
        let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        // Batch 4 tokens per quarter into a proven 128B output window so LLVM elides every
        // per-token table and slice bounds check in safe Rust.
        while let (Some(k0), Some(k1), Some(k2), Some(k3)) = (
            c0.get(i0..).and_then(|s| s.first_chunk::<4>()),
            c1.get(i1..).and_then(|s| s.first_chunk::<4>()),
            c2.get(i2..).and_then(|s| s.first_chunk::<4>()),
            c3.get(i3..).and_then(|s| s.first_chunk::<4>()),
        ) {
            let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                q0.get_mut(p0..).and_then(|s| s.first_chunk_mut::<128>()),
                q1.get_mut(p1..).and_then(|s| s.first_chunk_mut::<128>()),
                q2.get_mut(p2..).and_then(|s| s.first_chunk_mut::<128>()),
                q3.get_mut(p3..).and_then(|s| s.first_chunk_mut::<128>()),
            ) else {
                break;
            };

            let (x0, x1, x2, x3) = (
                usize::from(k0[0]),
                usize::from(k1[0]),
                usize::from(k2[0]),
                usize::from(k3[0]),
            );
            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut d0[0..16]);
            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut d1[0..16]);
            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut d2[0..16]);
            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut d3[0..16]);
            let mut lp0 = usize::from(lens[x0] & 31);
            let mut lp1 = usize::from(lens[x1] & 31);
            let mut lp2 = usize::from(lens[x2] & 31);
            let mut lp3 = usize::from(lens[x3] & 31);

            let (x0, x1, x2, x3) = (
                usize::from(k0[1]),
                usize::from(k1[1]),
                usize::from(k2[1]),
                usize::from(k3[1]),
            );
            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut d3[lp3..lp3 + 16]);
            lp0 += usize::from(lens[x0] & 31);
            lp1 += usize::from(lens[x1] & 31);
            lp2 += usize::from(lens[x2] & 31);
            lp3 += usize::from(lens[x3] & 31);

            let (x0, x1, x2, x3) = (
                usize::from(k0[2]),
                usize::from(k1[2]),
                usize::from(k2[2]),
                usize::from(k3[2]),
            );
            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut d3[lp3..lp3 + 16]);
            lp0 += usize::from(lens[x0] & 31);
            lp1 += usize::from(lens[x1] & 31);
            lp2 += usize::from(lens[x2] & 31);
            lp3 += usize::from(lens[x3] & 31);

            let (x0, x1, x2, x3) = (
                usize::from(k0[3]),
                usize::from(k1[3]),
                usize::from(k2[3]),
                usize::from(k3[3]),
            );
            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut d3[lp3..lp3 + 16]);
            p0 += lp0 + usize::from(lens[x0] & 31);
            p1 += lp1 + usize::from(lens[x1] & 31);
            p2 += lp2 + usize::from(lens[x2] & 31);
            p3 += lp3 + usize::from(lens[x3] & 31);

            i0 += 4;
            i1 += 4;
            i2 += 4;
            i3 += 4;
        }

        self.finish_u8_quarter(simd, &c0[i0..], q0, p0);
        self.finish_u8_quarter(simd, &c1[i1..], q1, p1);
        self.finish_u8_quarter(simd, &c2[i2..], q2, p2);
        self.finish_u8_quarter(simd, &c3[i3..], q3, p3);
    }

    /// Flat 4-quarter continuous `Sym12` decoder using branchless 64-bit word unpacking
    /// (`u64 >> ((ts & 1) * 4)`, 4 tokens per 6B advance) and batched 128B output windows for
    /// zero per-token bounds checks.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn decode_4quarter_u12<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        ts0: usize,
        te0: usize,
        q0: &mut [u8],
        ts1: usize,
        te1: usize,
        q1: &mut [u8],
        ts2: usize,
        te2: usize,
        q2: &mut [u8],
        ts3: usize,
        te3: usize,
        q3: &mut [u8],
    ) {
        let (tbl, lens) = self.tables_u12();
        let (sh0, sh1, sh2, sh3) = ((ts0 & 1) * 4, (ts1 & 1) * 4, (ts2 & 1) * 4, (ts3 & 1) * 4);

        let pay_window = |ts: usize, te: usize| -> &[u8] {
            let n4 = (te - ts) / 4;
            if n4 == 0 {
                return &[];
            }
            let bs = (ts * 3) >> 1;
            let be = (bs + n4 * 6 + 2).min(payload.len());
            &payload[bs..be]
        };

        let pay0 = pay_window(ts0, te0);
        let pay1 = pay_window(ts1, te1);
        let pay2 = pay_window(ts2, te2);
        let pay3 = pay_window(ts3, te3);
        let (mut b0, mut b1, mut b2, mut b3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        while let (Some(w0_b), Some(w1_b), Some(w2_b), Some(w3_b)) = (
            pay0.get(b0..).and_then(|s| s.first_chunk::<8>()),
            pay1.get(b1..).and_then(|s| s.first_chunk::<8>()),
            pay2.get(b2..).and_then(|s| s.first_chunk::<8>()),
            pay3.get(b3..).and_then(|s| s.first_chunk::<8>()),
        ) {
            let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                q0.get_mut(p0..).and_then(|s| s.first_chunk_mut::<128>()),
                q1.get_mut(p1..).and_then(|s| s.first_chunk_mut::<128>()),
                q2.get_mut(p2..).and_then(|s| s.first_chunk_mut::<128>()),
                q3.get_mut(p3..).and_then(|s| s.first_chunk_mut::<128>()),
            ) else {
                break;
            };

            let w0 = u64::from_le_bytes(*w0_b) >> sh0;
            let w1 = u64::from_le_bytes(*w1_b) >> sh1;
            let w2 = u64::from_le_bytes(*w2_b) >> sh2;
            let w3 = u64::from_le_bytes(*w3_b) >> sh3;

            let (a0, a1, a2, a3) = (
                (w0 & 0xFFF) as usize,
                (w1 & 0xFFF) as usize,
                (w2 & 0xFFF) as usize,
                (w3 & 0xFFF) as usize,
            );
            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d0[0..16]);
            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d1[0..16]);
            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d2[0..16]);
            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d3[0..16]);
            let mut lp0 = usize::from(lens[a0] & 31);
            let mut lp1 = usize::from(lens[a1] & 31);
            let mut lp2 = usize::from(lens[a2] & 31);
            let mut lp3 = usize::from(lens[a3] & 31);

            let (a0, a1, a2, a3) = (
                ((w0 >> 12) & 0xFFF) as usize,
                ((w1 >> 12) & 0xFFF) as usize,
                ((w2 >> 12) & 0xFFF) as usize,
                ((w3 >> 12) & 0xFFF) as usize,
            );
            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d3[lp3..lp3 + 16]);
            lp0 += usize::from(lens[a0] & 31);
            lp1 += usize::from(lens[a1] & 31);
            lp2 += usize::from(lens[a2] & 31);
            lp3 += usize::from(lens[a3] & 31);

            let (a0, a1, a2, a3) = (
                ((w0 >> 24) & 0xFFF) as usize,
                ((w1 >> 24) & 0xFFF) as usize,
                ((w2 >> 24) & 0xFFF) as usize,
                ((w3 >> 24) & 0xFFF) as usize,
            );
            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d3[lp3..lp3 + 16]);
            lp0 += usize::from(lens[a0] & 31);
            lp1 += usize::from(lens[a1] & 31);
            lp2 += usize::from(lens[a2] & 31);
            lp3 += usize::from(lens[a3] & 31);

            let (a0, a1, a2, a3) = (
                ((w0 >> 36) & 0xFFF) as usize,
                ((w1 >> 36) & 0xFFF) as usize,
                ((w2 >> 36) & 0xFFF) as usize,
                ((w3 >> 36) & 0xFFF) as usize,
            );
            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d3[lp3..lp3 + 16]);
            p0 += lp0 + usize::from(lens[a0] & 31);
            p1 += lp1 + usize::from(lens[a1] & 31);
            p2 += lp2 + usize::from(lens[a2] & 31);
            p3 += lp3 + usize::from(lens[a3] & 31);

            b0 += 6;
            b1 += 6;
            b2 += 6;
            b3 += 6;
        }

        self.finish_u12_quarter(simd, payload, ts0 + (b0 / 6) * 4, te0, q0, p0);
        self.finish_u12_quarter(simd, payload, ts1 + (b1 / 6) * 4, te1, q1, p1);
        self.finish_u12_quarter(simd, payload, ts2 + (b2 / 6) * 4, te2, q2, p2);
        self.finish_u12_quarter(simd, payload, ts3 + (b3 / 6) * 4, te3, q3, p3);
    }

    #[inline(always)]
    fn finish_u8_quarter<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        let (tbl, lens) = self.tables_u8();
        let mut i = 0usize;
        while let Some(k) = comp.get(i..).and_then(|s| s.first_chunk::<4>()) {
            let Some(d) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>()) else {
                break;
            };
            let x0 = usize::from(k[0]);
            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut d[0..16]);
            let mut lp = usize::from(lens[x0] & 31);
            let x1 = usize::from(k[1]);
            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut d[lp..lp + 16]);
            lp += usize::from(lens[x1] & 31);
            let x2 = usize::from(k[2]);
            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut d[lp..lp + 16]);
            lp += usize::from(lens[x2] & 31);
            let x3 = usize::from(k[3]);
            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut d[lp..lp + 16]);
            pos += lp + usize::from(lens[x3] & 31);
            i += 4;
        }
        while i < comp.len() && pos + 16 <= dst.len() {
            let x = usize::from(comp[i]);
            u8x16::from_slice(simd, &tbl[x]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[x]);
            i += 1;
        }
        self.finish_u8_safe(&comp[i..], dst, pos);
    }

    #[inline(always)]
    fn finish_u12_quarter<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        mut t: usize,
        te: usize,
        dst: &mut [u8],
        mut pos: usize,
    ) {
        let (tbl, lens) = self.tables_u12();
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
            && let Some(d) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>())
        {
            let w = u64::from_le_bytes(*chunk) >> sh;
            let a0 = (w & 0xFFF) as usize;
            let a1 = ((w >> 12) & 0xFFF) as usize;
            let a2 = ((w >> 24) & 0xFFF) as usize;
            let a3 = ((w >> 36) & 0xFFF) as usize;
            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut d[0..16]);
            let mut lp = usize::from(lens[a0] & 31);
            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut d[lp..lp + 16]);
            lp += usize::from(lens[a1] & 31);
            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut d[lp..lp + 16]);
            lp += usize::from(lens[a2] & 31);
            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut d[lp..lp + 16]);
            pos += lp + usize::from(lens[a3] & 31);
            b += 6;
            t += 4;
        }
        while t < te && pos + 16 <= dst.len() {
            let c = read_u12_token(payload, t);
            u8x16::from_slice(simd, &tbl[c]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c]);
            t += 1;
        }
        self.finish_u12_safe(payload, t, te, dst, pos);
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
    pub(crate) fn finish_u12_safe(
        &self,
        payload: &[u8],
        mut t: usize,
        te: usize,
        dst: &mut [u8],
        mut pos: usize,
    ) {
        while t < te {
            let phrase = self.phrase(read_u12_token(payload, t));
            dst[pos..pos + phrase.len()].copy_from_slice(phrase);
            pos += phrase.len();
            t += 1;
        }
    }
}

/// Branchless single 12-bit token read at arbitrary (even or odd) token index `tok_idx`.
#[inline(always)]
pub(crate) fn read_u12_token(payload: &[u8], tok_idx: usize) -> usize {
    let b = (tok_idx * 3) >> 1;
    let word = u16::from_le_bytes([payload[b], payload[b + 1]]);
    usize::from((word >> ((tok_idx & 1) * 4)) & 0x0FFF)
}

/// Unpack a 3-byte little-endian 12-bit pair `(c0, c1)` (both guaranteed `< 4096`).
#[inline(always)]
pub(crate) fn unpack_u12_pair(ch: [u8; 3]) -> (usize, usize) {
    let (b0, b1, b2) = (usize::from(ch[0]), usize::from(ch[1]), usize::from(ch[2]));
    let c0 = b0 | ((b1 & 0x0F) << 8);
    let c1 = (b1 >> 4) | (b2 << 4);
    (c0, c1)
}
