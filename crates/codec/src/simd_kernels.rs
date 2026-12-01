//! Portable-SIMD micro-kernels built exclusively on `fearless_simd`.

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32, u8x64, u16x8};

/// Fast `fearless_simd` byte checksum (4-way unrolled lane accumulation) used to prevent dead-code
/// elimination and expose CPU store-to-load forwarding stalls after decompression.
#[must_use]
pub fn simd_checksum(bytes: &[u8]) -> u64 {
    dispatch!(Level::new(), simd => simd_checksum_impl(simd, bytes))
}

#[inline(always)]
fn simd_checksum_impl<S: Simd>(simd: S, bytes: &[u8]) -> u64 {
    let mut acc0 = u8x16::splat(simd, 0);
    let mut acc1 = u8x16::splat(simd, 0);
    let mut acc2 = u8x16::splat(simd, 0);
    let mut acc3 = u8x16::splat(simd, 0);

    let (chunks64, rem) = bytes.as_chunks::<64>();
    for chunk in chunks64 {
        let v0 = u8x16::from_slice(simd, &chunk[0..16]);
        let v1 = u8x16::from_slice(simd, &chunk[16..32]);
        let v2 = u8x16::from_slice(simd, &chunk[32..48]);
        let v3 = u8x16::from_slice(simd, &chunk[48..64]);
        acc0 += v0;
        acc1 += v1;
        acc2 += v2;
        acc3 += v3;
    }

    let (chunks16, tail) = rem.as_chunks::<16>();
    for chunk in chunks16 {
        let v = u8x16::from_slice(simd, chunk);
        acc0 += v;
    }

    let combined = acc0 + acc1 + acc2 + acc3;
    let arr: [u8; 16] = *combined;
    let mut out = u64::from_le_bytes([
        arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7],
    ]) ^ u64::from_le_bytes([
        arr[8], arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15],
    ]);
    for &b in tail {
        out = out
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(u64::from(b));
    }
    out
}

/// Hardware speed-of-light micro-kernel 1: 16-entry LUT `swizzle_dyn` (`vqtbl1q_u8` on NEON).
pub fn micro_swizzle16_expand_4b(codes: &[u8], luts: &[[u8; 16]; 4], out: &mut [u8]) {
    dispatch!(Level::new(), simd => micro_swizzle16_impl(simd, codes, luts, out));
}

#[inline(always)]
fn micro_swizzle16_impl<S: Simd>(simd: S, codes: &[u8], luts: &[[u8; 16]; 4], out: &mut [u8]) {
    let t0 = u8x16::from_slice(simd, &luts[0]);
    let t1 = u8x16::from_slice(simd, &luts[1]);
    let t2 = u8x16::from_slice(simd, &luts[2]);
    let t3 = u8x16::from_slice(simd, &luts[3]);

    let n = codes.len() / 16;
    for i in 0..n {
        let idx = u8x16::from_slice(simd, &codes[i * 16..i * 16 + 16]);
        let b0 = t0.swizzle_dyn(idx);
        let b1 = t1.swizzle_dyn(idx);
        let b2 = t2.swizzle_dyn(idx);
        let b3 = t3.swizzle_dyn(idx);
        interleave_4x16(b0, b1, b2, b3, &mut out[i * 64..i * 64 + 64]);
    }
}

/// Hardware speed-of-light micro-kernel 2: 64-entry LUT `u8x64::swizzle_dyn` (`vqtbl4q_u8` on NEON).
pub fn micro_swizzle64_expand_4b(codes: &[u8], luts: &[[u8; 64]; 4], out: &mut [u8]) {
    dispatch!(Level::new(), simd => micro_swizzle64_impl(simd, codes, luts, out));
}

#[inline(always)]
fn micro_swizzle64_impl<S: Simd>(simd: S, codes: &[u8], luts: &[[u8; 64]; 4], out: &mut [u8]) {
    let t0 = u8x64::from_slice(simd, &luts[0]);
    let t1 = u8x64::from_slice(simd, &luts[1]);
    let t2 = u8x64::from_slice(simd, &luts[2]);
    let t3 = u8x64::from_slice(simd, &luts[3]);

    let n = codes.len() / 64;
    for i in 0..n {
        let idx = u8x64::from_slice(simd, &codes[i * 64..i * 64 + 64]);
        let b0 = t0.swizzle_dyn(idx);
        let b1 = t1.swizzle_dyn(idx);
        let b2 = t2.swizzle_dyn(idx);
        let b3 = t3.swizzle_dyn(idx);

        let (b0_lo32, b0_hi32) = b0.split();
        let (b1_lo32, b1_hi32) = b1.split();
        let (b2_lo32, b2_hi32) = b2.split();
        let (b3_lo32, b3_hi32) = b3.split();

        let (b0_0, b0_1) = b0_lo32.split();
        let (b0_2, b0_3) = b0_hi32.split();
        let (b1_0, b1_1) = b1_lo32.split();
        let (b1_2, b1_3) = b1_hi32.split();
        let (b2_0, b2_1) = b2_lo32.split();
        let (b2_2, b2_3) = b2_hi32.split();
        let (b3_0, b3_1) = b3_lo32.split();
        let (b3_2, b3_3) = b3_hi32.split();

        let dst = &mut out[i * 256..i * 256 + 256];
        interleave_4x16(b0_0, b1_0, b2_0, b3_0, &mut dst[0..64]);
        interleave_4x16(b0_1, b1_1, b2_1, b3_1, &mut dst[64..128]);
        interleave_4x16(b0_2, b1_2, b2_2, b3_2, &mut dst[128..192]);
        interleave_4x16(b0_3, b1_3, b2_3, b3_3, &mut dst[192..256]);
    }
}

/// Hardware speed-of-light micro-kernel 3: 4-bit Nibble Radix unpack (2:1 compression -> 64B/iter).
pub fn micro_nibble16_unpack(packed: &[u8], alphabet: &[u8; 16], out: &mut [u8]) {
    dispatch!(Level::new(), simd => micro_nibble16_impl(simd, packed, alphabet, out));
}

#[inline(always)]
fn micro_nibble16_impl<S: Simd>(simd: S, packed: &[u8], alphabet: &[u8; 16], out: &mut [u8]) {
    let lut = u8x16::from_slice(simd, alphabet);
    let mask_lo = u8x16::splat(simd, 0x0F);

    let n = packed.len() / 32;
    for i in 0..n {
        let p0 = u8x16::from_slice(simd, &packed[i * 32..i * 32 + 16]);
        let p1 = u8x16::from_slice(simd, &packed[i * 32 + 16..i * 32 + 32]);

        let lo0 = lut.swizzle_dyn(p0 & mask_lo);
        let hi0 = lut.swizzle_dyn(p0 >> 4);
        let lo1 = lut.swizzle_dyn(p1 & mask_lo);
        let hi1 = lut.swizzle_dyn(p1 >> 4);

        let dst = &mut out[i * 64..i * 64 + 64];
        lo0.zip_low(hi0).store_slice(&mut dst[0..16]);
        lo0.zip_high(hi0).store_slice(&mut dst[16..32]);
        lo1.zip_low(hi1).store_slice(&mut dst[32..48]);
        lo1.zip_high(hi1).store_slice(&mut dst[48..64]);
    }
}

/// Hardware speed-of-light micro-kernel 4: 6-bit Radix64 unpack (4 chars from 3 bytes -> 1.33x).
pub fn micro_radix64_unpack(packed: &[u8], alphabet: &[u8; 64], out: &mut [u8]) {
    dispatch!(Level::new(), simd => micro_radix64_impl(simd, packed, alphabet, out));
}

#[inline(always)]
fn micro_radix64_impl<S: Simd>(simd: S, packed: &[u8], alphabet: &[u8; 64], out: &mut [u8]) {
    let lut_lo = u8x32::from_slice(simd, &alphabet[0..32]);
    let lut_hi = u8x32::from_slice(simd, &alphabet[32..64]);
    let idx_a = u8x16::from_slice(simd, &[0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11]);
    let idx_b = u8x16::from_slice(
        simd,
        &[16, 1, 2, 16, 16, 4, 5, 16, 16, 7, 8, 16, 16, 10, 11, 16],
    );
    let m0 = u8x16::from_slice(
        simd,
        &[0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0],
    );
    let m1 = u8x16::from_slice(
        simd,
        &[0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0],
    );
    let m2 = u8x16::from_slice(
        simd,
        &[0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0],
    );
    let m3 = u8x16::from_slice(
        simd,
        &[0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F, 0, 0, 0, 0x3F],
    );

    // Leave 4 bytes slack so we can do direct 16-byte loads without copying into a temp buffer
    let n = packed.len().saturating_sub(4) / 24;
    for i in 0..n {
        let v0 = u8x16::from_slice(simd, &packed[i * 24..i * 24 + 16]);
        let v1 = u8x16::from_slice(simd, &packed[i * 24 + 12..i * 24 + 28]);

        let c0 = unpack_12_to_16_sixbit(v0, idx_a, idx_b, m0, m1, m2, m3);
        let c1 = unpack_12_to_16_sixbit(v1, idx_a, idx_b, m0, m1, m2, m3);
        let c32 = c0.combine(c1);
        let out32 = lut_lo.concat_swizzle_dyn(lut_hi, c32);
        out32.store_slice(&mut out[i * 32..i * 32 + 32]);
    }
}

#[inline(always)]
fn unpack_12_to_16_sixbit<S: Simd>(
    v: u8x16<S>,
    idx_a: u8x16<S>,
    idx_b: u8x16<S>,
    m0: u8x16<S>,
    m1: u8x16<S>,
    m2: u8x16<S>,
    m3: u8x16<S>,
) -> u8x16<S> {
    let a = v.swizzle_dyn_precise(idx_a);
    let b = v.swizzle_dyn_precise(idx_b);
    let s0 = a & m0;
    let s1 = ((a >> 6) | (b << 2)) & m1;
    let s2 = ((a >> 4) | (b << 4)) & m2;
    let s3 = (a >> 2) & m3;
    s0 | s1 | s2 | s3
}

#[inline(always)]
pub(crate) fn interleave_4x16<S: Simd>(
    b0: u8x16<S>,
    b1: u8x16<S>,
    b2: u8x16<S>,
    b3: u8x16<S>,
    dst: &mut [u8],
) {
    let p01_lo = b0.zip_low(b1).bitcast::<u16x8<S>>();
    let p01_hi = b0.zip_high(b1).bitcast::<u16x8<S>>();
    let p23_lo = b2.zip_low(b3).bitcast::<u16x8<S>>();
    let p23_hi = b2.zip_high(b3).bitcast::<u16x8<S>>();

    p01_lo
        .zip_low(p23_lo)
        .to_bytes()
        .store_slice(&mut dst[0..16]);
    p01_lo
        .zip_high(p23_lo)
        .to_bytes()
        .store_slice(&mut dst[16..32]);
    p01_hi
        .zip_low(p23_hi)
        .to_bytes()
        .store_slice(&mut dst[32..48]);
    p01_hi
        .zip_high(p23_hi)
        .to_bytes()
        .store_slice(&mut dst[48..64]);
}
