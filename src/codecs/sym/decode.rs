//! Fixed-size 16B-stride `fearless_simd` and branchless random-access decoders for `SymWidth::U8`
//! and continuous bit-packed `SymWidth::U12`.

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{MAX_SYMS, SymDict, SymWidth};
use crate::errors::CodecError;

/// Unpack 4 consecutive `U8` codes into `usize` table indices (`0..256`).
#[inline(always)]
fn unpack_u8_quad(chunk: [u8; 4]) -> [usize; 4] {
    [
        usize::from(chunk[0]),
        usize::from(chunk[1]),
        usize::from(chunk[2]),
        usize::from(chunk[3]),
    ]
}

/// Unpack 4 consecutive 12-bit `U12` codes masked to power-of-two table capacity `N`
/// (`N` in `{16, 64, 256, 512, 1024, 2048, 4096}`), shifted by `sh` (`0` for even start token,
/// `4` for odd start token). Every valid code is `< n_syms <= N`, so `& (N - 1)` is a no-op
/// on valid streams while letting LLVM statically elide table bounds checks.
#[inline(always)]
fn unpack_u12_quad<const N: usize>(chunk: [u8; 8], sh: usize) -> [usize; 4] {
    let mask = (N - 1) as u64;
    let w = u64::from_le_bytes(chunk) >> sh;
    [
        (w & mask) as usize,
        ((w >> 12) & mask) as usize,
        ((w >> 24) & mask) as usize,
        ((w >> 36) & mask) as usize,
    ]
}

/// Emit 4 phrases into a proven 128B output window using scalar 16B copies (zero bounds checks).
#[inline(always)]
fn emit_4_tokens_128_scalar<const N: usize>(
    codes: [usize; 4],
    tbl: &[[u8; 16]; N],
    lens: &[u8; N],
    win: &mut [u8; 128],
) -> usize {
    win[0..16].copy_from_slice(&tbl[codes[0]]);
    let mut lp = usize::from(lens[codes[0]] & 31);
    win[lp..lp + 16].copy_from_slice(&tbl[codes[1]]);
    lp += usize::from(lens[codes[1]] & 31);
    win[lp..lp + 16].copy_from_slice(&tbl[codes[2]]);
    lp += usize::from(lens[codes[2]] & 31);
    win[lp..lp + 16].copy_from_slice(&tbl[codes[3]]);
    lp + usize::from(lens[codes[3]] & 31)
}

/// Emit 4 phrases into a proven 128B output window using `u8x16` SIMD stores (zero bounds checks).
#[inline(always)]
fn emit_4_tokens_128_simd<S: Simd, const N: usize>(
    simd: S,
    codes: [usize; 4],
    tbl: &[[u8; 16]; N],
    lens: &[u8; N],
    win: &mut [u8; 128],
) -> usize {
    u8x16::from_slice(simd, &tbl[codes[0]]).store_slice(&mut win[0..16]);
    let mut lp = usize::from(lens[codes[0]] & 31);
    u8x16::from_slice(simd, &tbl[codes[1]]).store_slice(&mut win[lp..lp + 16]);
    lp += usize::from(lens[codes[1]] & 31);
    u8x16::from_slice(simd, &tbl[codes[2]]).store_slice(&mut win[lp..lp + 16]);
    lp += usize::from(lens[codes[2]] & 31);
    u8x16::from_slice(simd, &tbl[codes[3]]).store_slice(&mut win[lp..lp + 16]);
    lp + usize::from(lens[codes[3]] & 31)
}

/// Emit 4 phrases per quarter across four disjoint 128B windows, interleaving token-by-token
/// across all four quarters for 4-way address-generation ILP with zero per-token bounds checks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn emit_4_tokens_4q_128_simd<S: Simd, const N: usize>(
    simd: S,
    codes: [[usize; 4]; 4],
    tbl: &[[u8; 16]; N],
    lens: &[u8; N],
    d0: &mut [u8; 128],
    d1: &mut [u8; 128],
    d2: &mut [u8; 128],
    d3: &mut [u8; 128],
) -> [usize; 4] {
    let [c0, c1, c2, c3] = codes;
    u8x16::from_slice(simd, &tbl[c0[0]]).store_slice(&mut d0[0..16]);
    u8x16::from_slice(simd, &tbl[c1[0]]).store_slice(&mut d1[0..16]);
    u8x16::from_slice(simd, &tbl[c2[0]]).store_slice(&mut d2[0..16]);
    u8x16::from_slice(simd, &tbl[c3[0]]).store_slice(&mut d3[0..16]);
    let mut lp0 = usize::from(lens[c0[0]] & 31);
    let mut lp1 = usize::from(lens[c1[0]] & 31);
    let mut lp2 = usize::from(lens[c2[0]] & 31);
    let mut lp3 = usize::from(lens[c3[0]] & 31);

    macro_rules! emit_step {
        ($idx:literal) => {
            u8x16::from_slice(simd, &tbl[c0[$idx]]).store_slice(&mut d0[lp0..lp0 + 16]);
            u8x16::from_slice(simd, &tbl[c1[$idx]]).store_slice(&mut d1[lp1..lp1 + 16]);
            u8x16::from_slice(simd, &tbl[c2[$idx]]).store_slice(&mut d2[lp2..lp2 + 16]);
            u8x16::from_slice(simd, &tbl[c3[$idx]]).store_slice(&mut d3[lp3..lp3 + 16]);
            lp0 += usize::from(lens[c0[$idx]] & 31);
            lp1 += usize::from(lens[c1[$idx]] & 31);
            lp2 += usize::from(lens[c2[$idx]] & 31);
            lp3 += usize::from(lens[c3[$idx]] & 31);
        };
    }
    emit_step!(1);
    emit_step!(2);
    emit_step!(3);
    [lp0, lp1, lp2, lp3]
}

/// Dispatch a const-generic `U12` helper once per call based on `self.table_cap()`.
macro_rules! dispatch_u12_tier {
    ($self:expr, $method:ident $(, $arg:expr)*) => {
        match $self.table_cap() {
            16 => $self.$method::<16>($($arg),*),
            64 => $self.$method::<64>($($arg),*),
            256 => $self.$method::<256>($($arg),*),
            512 => $self.$method::<512>($($arg),*),
            1024 => $self.$method::<1024>($($arg),*),
            2048 => $self.$method::<2048>($($arg),*),
            _ => $self.$method::<MAX_SYMS>($($arg),*),
        }
    };
}

impl SymDict {
    /// Validate and decode a contiguous slice `comp` into `dst[..expected_len]` in a single pass
    /// (used during deserialization of compressed anchor tables).
    pub(crate) fn decode_checked(
        &self,
        comp: &[u8],
        expected_len: usize,
        dst: &mut [u8],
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
        if dst.len() < expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        let mut pos = 0usize;
        match self.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    if idx >= self.n_syms {
                        return Err(CodecError::CorruptBlock {
                            detail: "U8 symbol code out of dictionary bounds",
                        });
                    }
                    let p = self.phrase(idx);
                    if p.len() > expected_len - pos {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                    dst[pos..pos + p.len()].copy_from_slice(p);
                    pos += p.len();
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
                    let p0 = self.phrase(c0);
                    if p0.len() > expected_len - pos {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                    dst[pos..pos + p0.len()].copy_from_slice(p0);
                    pos += p0.len();
                    let p1 = self.phrase(c1);
                    if p1.len() > expected_len - pos {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                    dst[pos..pos + p1.len()].copy_from_slice(p1);
                    pos += p1.len();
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
                    let p0 = self.phrase(c0);
                    if p0.len() > expected_len - pos {
                        return Err(CodecError::CorruptBlock {
                            detail: "symbol payload decoded length does not match row length",
                        });
                    }
                    dst[pos..pos + p0.len()].copy_from_slice(p0);
                    pos += p0.len();
                }
            }
        }
        if pos != expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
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
        if ts >= te || self.n_syms == 0 {
            return 0;
        }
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
            SymWidth::U12 => dispatch_u12_tier!(self, decode_ra_u12_n, payload, ts, te, dst),
        }
    }

    /// Exact-capacity single-row random-access decode of token range `[ts..te)` into `dst`
    /// without requiring tail padding on either `dst` or `payload`.
    ///
    /// Uses fast 16B-stride writes while `pos + 16 <= dst.len()` and switches to exact phrase
    /// copies only for the final `<= 15` bytes.
    #[inline]
    pub(crate) fn decode_ra_tokens_exact(
        &self,
        payload: &[u8],
        ts: usize,
        te: usize,
        dst: &mut [u8],
    ) -> usize {
        if ts >= te || self.n_syms == 0 {
            return 0;
        }
        match self.width {
            SymWidth::U8 => {
                let (tbl, lens) = self.tables_u8();
                let mut pos = 0usize;
                let mut i = ts;
                while i < te && pos + 16 <= dst.len() {
                    let idx = usize::from(payload[i]);
                    dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                    pos += usize::from(lens[idx]);
                    i += 1;
                }
                while i < te {
                    let phrase = self.phrase(usize::from(payload[i]));
                    dst[pos..pos + phrase.len()].copy_from_slice(phrase);
                    pos += phrase.len();
                    i += 1;
                }
                pos
            }
            SymWidth::U12 => dispatch_u12_tier!(self, decode_ra_u12_exact_n, payload, ts, te, dst),
        }
    }

    #[inline]
    fn decode_ra_u12_exact_n<const N: usize>(
        &self,
        payload: &[u8],
        ts: usize,
        te: usize,
        dst: &mut [u8],
    ) -> usize {
        let (tbl, lens) = self.tables_const::<N>();
        let mask = N - 1;
        let mut t = ts;
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        let mut pos = 0usize;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
            && let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>())
        {
            pos += emit_4_tokens_128_scalar(unpack_u12_quad::<N>(*chunk, sh), tbl, lens, win);
            b += 6;
            t += 4;
        }
        while t < te && pos + 16 <= dst.len() {
            let c = read_u12_token(payload, t) & mask;
            dst[pos..pos + 16].copy_from_slice(&tbl[c]);
            pos += usize::from(lens[c]);
            t += 1;
        }
        while t < te {
            let phrase = self.phrase(read_u12_token(payload, t));
            dst[pos..pos + phrase.len()].copy_from_slice(phrase);
            pos += phrase.len();
            t += 1;
        }
        pos
    }

    #[inline]
    fn decode_ra_u12_n<const N: usize>(
        &self,
        payload: &[u8],
        ts: usize,
        te: usize,
        dst: &mut [u8],
    ) -> usize {
        let (tbl, lens) = self.tables_const::<N>();
        let mask32 = (N - 1) as u32;
        let mask = N - 1;
        let mut t = ts;
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        let mut pos = 0usize;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
            && let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>())
        {
            pos += emit_4_tokens_128_scalar(unpack_u12_quad::<N>(*chunk, sh), tbl, lens, win);
            b += 6;
            t += 4;
        }
        while t + 2 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
            && let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<48>())
        {
            let w = u32::from_le_bytes(*chunk) >> sh;
            let c0 = (w & mask32) as usize;
            let c1 = ((w >> 12) & mask32) as usize;
            win[0..16].copy_from_slice(&tbl[c0]);
            let lp = usize::from(lens[c0] & 31);
            win[lp..lp + 16].copy_from_slice(&tbl[c1]);
            pos += lp + usize::from(lens[c1] & 31);
            b += 3;
            t += 2;
        }
        while t < te {
            let c = read_u12_token(payload, t) & mask;
            dst[pos..pos + 16].copy_from_slice(&tbl[c]);
            pos += usize::from(lens[c]);
            t += 1;
        }
        pos
    }

    /// Single-stream `Sym8` SIMD decode into `dst` (caller ensures `dst` has >= 16B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u8_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        if comp.is_empty() || self.n_syms == 0 {
            return 0;
        }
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
        if ts >= te || self.n_syms == 0 {
            return 0;
        }
        match self.table_cap() {
            16 => self.decode_u12_tokens_simd_n::<S, 16>(simd, payload, ts, te, dst),
            64 => self.decode_u12_tokens_simd_n::<S, 64>(simd, payload, ts, te, dst),
            256 => self.decode_u12_tokens_simd_n::<S, 256>(simd, payload, ts, te, dst),
            512 => self.decode_u12_tokens_simd_n::<S, 512>(simd, payload, ts, te, dst),
            1024 => self.decode_u12_tokens_simd_n::<S, 1024>(simd, payload, ts, te, dst),
            2048 => self.decode_u12_tokens_simd_n::<S, 2048>(simd, payload, ts, te, dst),
            _ => self.decode_u12_tokens_simd_n::<S, MAX_SYMS>(simd, payload, ts, te, dst),
        }
    }

    #[inline(always)]
    fn decode_u12_tokens_simd_n<S: Simd, const N: usize>(
        &self,
        simd: S,
        payload: &[u8],
        ts: usize,
        te: usize,
        dst: &mut [u8],
    ) -> usize {
        let (tbl, lens) = self.tables_const::<N>();
        let mask32 = (N - 1) as u32;
        let mask = N - 1;
        let mut t = ts;
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        let mut pos = 0usize;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
        {
            let codes = unpack_u12_quad::<N>(*chunk, sh);
            if let Some(win) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>()) {
                pos += emit_4_tokens_128_simd(simd, codes, tbl, lens, win);
            } else {
                for c in codes {
                    u8x16::from_slice(simd, &tbl[c]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c]);
                }
            }
            b += 6;
            t += 4;
        }
        while t + 2 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
        {
            let w = u32::from_le_bytes(*chunk) >> sh;
            let c0 = (w & mask32) as usize;
            let c1 = ((w >> 12) & mask32) as usize;
            u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c0]);
            u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 16]);
            pos += usize::from(lens[c1]);
            b += 3;
            t += 2;
        }
        while t < te {
            let c = read_u12_token(payload, t) & mask;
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
        if self.n_syms == 0 || (c0.is_empty() && c1.is_empty() && c2.is_empty() && c3.is_empty()) {
            return;
        }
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

            let adv = emit_4_tokens_4q_128_simd(
                simd,
                [
                    unpack_u8_quad(*k0),
                    unpack_u8_quad(*k1),
                    unpack_u8_quad(*k2),
                    unpack_u8_quad(*k3),
                ],
                tbl,
                lens,
                d0,
                d1,
                d2,
                d3,
            );
            p0 += adv[0];
            p1 += adv[1];
            p2 += adv[2];
            p3 += adv[3];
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
        if self.n_syms == 0 || (ts0 >= te0 && ts1 >= te1 && ts2 >= te2 && ts3 >= te3) {
            return;
        }
        macro_rules! go {
            ($n:expr) => {
                self.decode_4quarter_u12_n::<S, $n>(
                    simd, payload, ts0, te0, q0, ts1, te1, q1, ts2, te2, q2, ts3, te3, q3,
                )
            };
        }
        match self.table_cap() {
            16 => go!(16),
            64 => go!(64),
            256 => go!(256),
            512 => go!(512),
            1024 => go!(1024),
            2048 => go!(2048),
            _ => go!(MAX_SYMS),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_4quarter_u12_n<S: Simd, const N: usize>(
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
        let (tbl, lens) = self.tables_const::<N>();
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

            let adv = emit_4_tokens_4q_128_simd(
                simd,
                [
                    unpack_u12_quad::<N>(*w0_b, sh0),
                    unpack_u12_quad::<N>(*w1_b, sh1),
                    unpack_u12_quad::<N>(*w2_b, sh2),
                    unpack_u12_quad::<N>(*w3_b, sh3),
                ],
                tbl,
                lens,
                d0,
                d1,
                d2,
                d3,
            );
            p0 += adv[0];
            p1 += adv[1];
            p2 += adv[2];
            p3 += adv[3];
            b0 += 6;
            b1 += 6;
            b2 += 6;
            b3 += 6;
        }

        self.finish_u12_quarter_n::<S, N>(simd, payload, ts0 + (b0 / 6) * 4, te0, q0, p0);
        self.finish_u12_quarter_n::<S, N>(simd, payload, ts1 + (b1 / 6) * 4, te1, q1, p1);
        self.finish_u12_quarter_n::<S, N>(simd, payload, ts2 + (b2 / 6) * 4, te2, q2, p2);
        self.finish_u12_quarter_n::<S, N>(simd, payload, ts3 + (b3 / 6) * 4, te3, q3, p3);
    }

    #[inline(always)]
    fn finish_u8_quarter<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        let (tbl, lens) = self.tables_u8();
        let mut i = 0usize;
        while let Some(k) = comp.get(i..).and_then(|s| s.first_chunk::<4>()) {
            let Some(d) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>()) else {
                break;
            };
            pos += emit_4_tokens_128_simd(simd, unpack_u8_quad(*k), tbl, lens, d);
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
    fn finish_u12_quarter_n<S: Simd, const N: usize>(
        &self,
        simd: S,
        payload: &[u8],
        mut t: usize,
        te: usize,
        dst: &mut [u8],
        mut pos: usize,
    ) {
        let (tbl, lens) = self.tables_const::<N>();
        let mask = N - 1;
        let sh = (t & 1) * 4;
        let mut b = (t * 3) >> 1;
        while t + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
            && let Some(d) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<128>())
        {
            pos += emit_4_tokens_128_simd(simd, unpack_u12_quad::<N>(*chunk, sh), tbl, lens, d);
            b += 6;
            t += 4;
        }
        while t < te && pos + 16 <= dst.len() {
            let c = read_u12_token(payload, t) & mask;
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
pub(super) fn read_u12_token(payload: &[u8], tok_idx: usize) -> usize {
    let b = (tok_idx * 3) >> 1;
    let word = u16::from_le_bytes([payload[b], payload[b + 1]]);
    usize::from((word >> ((tok_idx & 1) * 4)) & 0x0FFF)
}

/// Unpack a 3-byte little-endian 12-bit pair `(c0, c1)` (both guaranteed `< 4096`).
#[inline(always)]
pub(super) fn unpack_u12_pair(ch: [u8; 3]) -> (usize, usize) {
    let (b0, b1, b2) = (usize::from(ch[0]), usize::from(ch[1]), usize::from(ch[2]));
    let c0 = b0 | ((b1 & 0x0F) << 8);
    let c1 = (b1 >> 4) | (b2 << 4);
    (c0, c1)
}
