//! Preloaded-register `fearless_simd` decoders for `Nibble16`, `SkeletonNibble16`, and `Radix64`.

use fearless_simd::{Simd, prelude::*, u8x16, u8x32, u32x4};

use super::{Alpha16, Alpha64, SkeletonTemplate};

/// Preloaded `fearless_simd` LUT registers for hot `Nibble16` / `SkeletonNibble16` loops.
#[derive(Clone, Copy)]
pub(crate) struct NibbleSimdRegs<S: Simd> {
    pub(crate) lut: u8x16<S>,
    pub(crate) mask_lo: u8x16<S>,
}

impl<S: Simd> NibbleSimdRegs<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, alpha: &Alpha16) -> Self {
        Self {
            lut: u8x16::from_slice(simd, &alpha.alpha),
            mask_lo: u8x16::splat(simd, 0x0F),
        }
    }
}

/// Preloaded `fearless_simd` LUT registers for hot `Radix64` loops.
#[derive(Clone, Copy)]
pub(crate) struct Radix64SimdRegs<S: Simd> {
    pub(crate) lo: u8x32<S>,
    pub(crate) hi: u8x32<S>,
}

impl<S: Simd> Radix64SimdRegs<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, alpha: &Alpha64) -> Self {
        Self {
            lo: u8x32::from_slice(simd, &alpha.alpha[0..32]),
            hi: u8x32::from_slice(simd, &alpha.alpha[32..64]),
        }
    }
}

/// Preloaded `SkeletonNibble16` scatter registers for `<= 48B` templates with `<= 32` variable bytes.
#[derive(Clone, Copy)]
pub(crate) struct SkeletonSimdRegs<S: Simd> {
    pub(crate) fast: bool,
    pub(crate) chunks: usize,
    pub(crate) idx: [u8x16<S>; 3],
    pub(crate) cval: [u8x16<S>; 3],
}

impl<S: Simd> SkeletonSimdRegs<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, skel: &SkeletonTemplate) -> Self {
        Self {
            fast: skel.var_len <= 32 && skel.total_len <= 48,
            chunks: usize::from(skel.total_len).div_ceil(16),
            idx: [
                u8x16::from_slice(simd, &skel.out_src_idx[0]),
                u8x16::from_slice(simd, &skel.out_src_idx[1]),
                u8x16::from_slice(simd, &skel.out_src_idx[2]),
            ],
            cval: [
                u8x16::from_slice(simd, &skel.out_const_vals[0]),
                u8x16::from_slice(simd, &skel.out_const_vals[1]),
                u8x16::from_slice(simd, &skel.out_const_vals[2]),
            ],
        }
    }
}

impl SkeletonTemplate {
    /// Unified pure `fearless_simd` row decoder taking padded `comp_padded` (`&payload[ps..]`).
    ///
    /// Dispatches to the preloaded-register fast scatter path when `skel_regs.fast` (`var_len <= 32`
    /// and `total_len <= 48`, e.g. UUIDs and ISO timestamps) and falls back to the general 64B SIMD
    /// scatter path otherwise — always passing the padded payload slice so `var_len <= 30` never
    /// drops to the scalar nibble loop.
    #[inline(always)]
    pub(crate) fn decode_row_simd<S: Simd>(
        &self,
        simd: S,
        comp_padded: &[u8],
        regs: NibbleSimdRegs<S>,
        skel_regs: SkeletonSimdRegs<S>,
        alpha: &Alpha16,
        dst: &mut [u8],
    ) {
        if skel_regs.fast && comp_padded.len() >= 16 {
            self.decode_fast_simd(simd, comp_padded, regs, skel_regs, dst);
        } else {
            self.decode_simd(simd, comp_padded, regs, alpha, dst);
        }
    }

    /// Preloaded-register SIMD decode for `var_len <= 32` and `total_len <= 48` (e.g. 36B UUIDs).
    #[inline(always)]
    fn decode_fast_simd<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        regs: NibbleSimdRegs<S>,
        skel_regs: SkeletonSimdRegs<S>,
        dst: &mut [u8],
    ) {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = regs.lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.lut.swizzle_dyn(p >> 4);
        let v0 = lo.zip_low(hi);
        let v1 = lo.zip_high(hi);
        let req = skel_regs.chunks * 16;
        if dst.len() >= req {
            scatter_32var_chunks(v0, v1, skel_regs, dst);
        } else {
            let mut tmp = [0u8; 64];
            scatter_32var_chunks(v0, v1, skel_regs, &mut tmp);
            dst[..usize::from(self.total_len)].copy_from_slice(&tmp[..usize::from(self.total_len)]);
        }
    }

    /// General pure `fearless_simd` decode of any skeleton-nibble row (`total_len <= 64`).
    #[inline(always)]
    fn decode_simd<S: Simd>(
        &self,
        simd: S,
        comp_padded: &[u8],
        regs: NibbleSimdRegs<S>,
        alpha: &Alpha16,
        dst: &mut [u8],
    ) {
        let vl = usize::from(self.var_len);
        let tlen = usize::from(self.total_len);
        let n_chunks = tlen.div_ceil(16);
        let req = n_chunks * 16;

        let mut var_buf = [0u8; 64];
        decode_nibble16_simd(simd, comp_padded, vl, regs, alpha, &mut var_buf);
        let v_lo = u8x32::from_slice(simd, &var_buf[0..32]);
        let v_hi = u8x32::from_slice(simd, &var_buf[32..64]);

        let scatter = |out: &mut [u8]| {
            for c in 0..n_chunks {
                let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
                let (scattered, _) = v_lo
                    .concat_swizzle_dyn_precise(v_hi, idx.combine(idx))
                    .split();
                let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
                (scattered | cvals).store_slice(&mut out[c * 16..c * 16 + 16]);
            }
        };
        if dst.len() >= req {
            scatter(dst);
        } else {
            let mut tmp = [0u8; 64];
            scatter(&mut tmp);
            dst[..tlen].copy_from_slice(&tmp[..tlen]);
        }
    }
}

#[inline(always)]
fn scatter_32var_chunks<S: Simd>(
    v0: u8x16<S>,
    v1: u8x16<S>,
    skel_regs: SkeletonSimdRegs<S>,
    out: &mut [u8],
) {
    (v0.concat_swizzle_dyn_precise(v1, skel_regs.idx[0]) | skel_regs.cval[0])
        .store_slice(&mut out[0..16]);
    if skel_regs.chunks >= 2 {
        (v0.concat_swizzle_dyn_precise(v1, skel_regs.idx[1]) | skel_regs.cval[1])
            .store_slice(&mut out[16..32]);
        if skel_regs.chunks >= 3 {
            (v0.concat_swizzle_dyn_precise(v1, skel_regs.idx[2]) | skel_regs.cval[2])
                .store_slice(&mut out[32..48]);
        }
    }
}

/// Pure `fearless_simd` `Nibble16` row decode (`vqtbl1q_u8` + `zip`).
/// Caller may pass padded `comp` (`&payload[ps..]`) and padded `dst` (`>= rlen + 32`).
#[inline(always)]
pub(crate) fn decode_nibble16_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    rlen: usize,
    regs: NibbleSimdRegs<S>,
    alpha: &Alpha16,
    dst: &mut [u8],
) {
    if rlen <= 16 && comp.len() >= 16 && dst.len() >= 16 {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = regs.lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[0..16]);
        return;
    }
    if rlen <= 32 && comp.len() >= 16 && dst.len() >= 32 {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = regs.lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[0..16]);
        lo.zip_high(hi).store_slice(&mut dst[16..32]);
        return;
    }
    let mut bi = 0usize;
    let mut oi = 0usize;
    while oi + 32 <= rlen && bi + 16 <= comp.len() && oi + 32 <= dst.len() {
        let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let lo = regs.lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[oi..oi + 16]);
        lo.zip_high(hi).store_slice(&mut dst[oi + 16..oi + 32]);
        bi += 16;
        oi += 32;
    }
    if oi < rlen && rlen - oi <= 16 && bi + 16 <= comp.len() && oi + 16 <= dst.len() {
        let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let lo = regs.lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[oi..oi + 16]);
        return;
    }
    if oi < rlen && rlen - oi <= 32 && bi + 16 <= comp.len() && oi + 32 <= dst.len() {
        let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let lo = regs.lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[oi..oi + 16]);
        lo.zip_high(hi).store_slice(&mut dst[oi + 16..oi + 32]);
        return;
    }
    while oi < rlen {
        let byte = comp[bi];
        bi += 1;
        dst[oi] = alpha.alpha[usize::from(byte & 0x0F)];
        oi += 1;
        if oi < rlen {
            dst[oi] = alpha.alpha[usize::from(byte >> 4)];
            oi += 1;
        }
    }
}

/// Pure `fearless_simd` `Radix64` row decode (`u32x4` bit-scatter + `concat_swizzle_dyn`).
#[inline(always)]
pub(crate) fn decode_radix64_simd<S: Simd>(
    simd: S,
    comp_padded: &[u8],
    comp_len: usize,
    rlen: usize,
    regs: Radix64SimdRegs<S>,
    alpha: &Alpha64,
    dst: &mut [u8],
) {
    let shuf = u8x16::from_slice(
        simd,
        &[0, 1, 2, 16, 3, 4, 5, 16, 6, 7, 8, 16, 9, 10, 11, 16],
    );
    let m0 = u32x4::splat(simd, 0x0000_003F);
    let m1 = u32x4::splat(simd, 0x0000_3F00);
    let m2 = u32x4::splat(simd, 0x003F_0000);
    let m3 = u32x4::splat(simd, 0x3F00_0000);

    let mut bi = 0usize;
    let mut oi = 0usize;
    while oi < rlen && bi + 28 <= comp_padded.len() && oi + 32 <= dst.len() {
        let w0 = u8x16::from_slice(simd, &comp_padded[bi..bi + 16])
            .swizzle_dyn_precise(shuf)
            .bitcast::<u32x4<S>>();
        let w1 = u8x16::from_slice(simd, &comp_padded[bi + 12..bi + 28])
            .swizzle_dyn_precise(shuf)
            .bitcast::<u32x4<S>>();
        let i0 = ((w0 & m0) | ((w0 << 2) & m1) | ((w0 << 4) & m2) | ((w0 << 6) & m3)).to_bytes();
        let i1 = ((w1 & m0) | ((w1 << 2) & m1) | ((w1 << 4) & m2) | ((w1 << 6) & m3)).to_bytes();
        regs.lo
            .concat_swizzle_dyn(regs.hi, i0.combine(i1))
            .store_slice(&mut dst[oi..oi + 32]);
        bi += 24;
        oi += 32;
    }
    while oi < rlen && bi + 16 <= comp_padded.len() && oi + 16 <= dst.len() {
        let w0 = u8x16::from_slice(simd, &comp_padded[bi..bi + 16])
            .swizzle_dyn_precise(shuf)
            .bitcast::<u32x4<S>>();
        let i0 = ((w0 & m0) | ((w0 << 2) & m1) | ((w0 << 4) & m2) | ((w0 << 6) & m3)).to_bytes();
        let (out16, _) = regs.lo.concat_swizzle_dyn(regs.hi, i0.combine(i0)).split();
        out16.store_slice(&mut dst[oi..oi + 16]);
        bi += 12;
        oi += 16;
    }
    let mut bits = 0u32;
    let mut nbits = 0u32;
    while oi < rlen {
        while nbits < 6 && bi < comp_len {
            bits |= u32::from(comp_padded[bi]) << nbits;
            nbits += 8;
            bi += 1;
        }
        dst[oi] = alpha.alpha[(bits & 0x3F) as usize];
        bits >>= 6;
        nbits = nbits.saturating_sub(6);
        oi += 1;
    }
}
