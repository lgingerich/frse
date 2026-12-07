//! Preloaded-register `fearless_simd` decoders for `Nibble16`, `SkeletonNibble16`, and `Radix64`.

use fearless_simd::{Simd, prelude::*, u8x16, u8x32, u32x4};

use super::{Alphabet16, Alphabet64, SkeletonTemplate};
use crate::config::RESIDUAL_PADDING_BYTES;

/// Packed bytes the 32-digit `Radix64` SIMD step reads from `in_pos`: two 16-byte loads at
/// `in_pos` and `in_pos + 12`.
const RADIX64_LOAD_WINDOW_BYTES: usize = 12 + 16;
// Padding lets every row's last full SIMD step stay in the payload.
const _: () = assert!(RESIDUAL_PADDING_BYTES >= RADIX64_LOAD_WINDOW_BYTES);
const _: () = assert!(RESIDUAL_PADDING_BYTES >= 16);

/// Preloaded `fearless_simd` LUT registers for hot `Nibble16` / `SkeletonNibble16` loops.
#[derive(Clone, Copy)]
pub(crate) struct NibbleSimdRegisters<S: Simd> {
    pub(crate) lut: u8x16<S>,
    pub(crate) low_nibble_mask: u8x16<S>,
}

impl<S: Simd> NibbleSimdRegisters<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, alphabet: &Alphabet16) -> Self {
        Self {
            lut: u8x16::from_slice(simd, &alphabet.digit_bytes),
            low_nibble_mask: u8x16::splat(simd, 0x0F),
        }
    }
}

/// Preloaded `fearless_simd` LUT registers for hot `Radix64` loops.
#[derive(Clone, Copy)]
pub(crate) struct Radix64SimdRegisters<S: Simd> {
    pub(crate) low_half: u8x32<S>,
    pub(crate) high_half: u8x32<S>,
}

impl<S: Simd> Radix64SimdRegisters<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, alphabet: &Alphabet64) -> Self {
        Self {
            low_half: u8x32::from_slice(simd, &alphabet.digit_bytes[0..32]),
            high_half: u8x32::from_slice(simd, &alphabet.digit_bytes[32..64]),
        }
    }
}

/// Preloaded `SkeletonNibble16` scatter registers for `<= 48B` templates with `<= 32` variable bytes.
#[derive(Clone, Copy)]
pub(crate) struct SkeletonSimdRegisters<S: Simd> {
    pub(crate) use_fast_path: bool,
    /// 16-byte output chunks per row (`total_len.div_ceil(16) <= 4`).
    pub(crate) chunk_count: u8,
    pub(crate) source_indices: [u8x16<S>; 3],
    pub(crate) const_values: [u8x16<S>; 3],
}

impl<S: Simd> SkeletonSimdRegisters<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, skeleton: &SkeletonTemplate) -> Self {
        Self {
            use_fast_path: skeleton.var_len <= 32 && skeleton.total_len <= 48,
            chunk_count: skeleton.total_len.div_ceil(16),
            source_indices: [
                u8x16::from_slice(simd, &skeleton.output_source_indices[0]),
                u8x16::from_slice(simd, &skeleton.output_source_indices[1]),
                u8x16::from_slice(simd, &skeleton.output_source_indices[2]),
            ],
            const_values: [
                u8x16::from_slice(simd, &skeleton.output_const_values[0]),
                u8x16::from_slice(simd, &skeleton.output_const_values[1]),
                u8x16::from_slice(simd, &skeleton.output_const_values[2]),
            ],
        }
    }
}

/// Unified preloaded `fearless_simd` register bundle for any radix residual variant
/// (`Nibble16`, `Radix64`, or `SkeletonNibble16`), avoiding multi-`Option` register threading
/// across framed and columnar decode loops.
#[derive(Clone, Copy)]
pub(crate) enum RadixSimdRegisters<S: Simd> {
    Nibble16(NibbleSimdRegisters<S>),
    Radix64(Radix64SimdRegisters<S>),
    Skeleton {
        nibble: NibbleSimdRegisters<S>,
        skeleton: SkeletonSimdRegisters<S>,
        /// Packed bytes per row (`var_len.div_ceil(2) <= 32`).
        packed_len: u8,
        /// Decoded bytes per row (`<= 64`).
        total_len: u8,
    },
}

impl SkeletonTemplate {
    /// Unified pure `fearless_simd` row decoder taking padded `compressed_padded` (`&payload[start..]`).
    ///
    /// Dispatches to the preloaded-register fast scatter path when `skeleton_regs.use_fast_path`
    /// (`var_len <= 32` and `total_len <= 48`, e.g. UUIDs and ISO timestamps) and falls back to
    /// the general 64B SIMD scatter path otherwise — always passing the padded payload slice so
    /// `var_len <= 30` never drops to the scalar nibble loop.
    #[inline(always)]
    pub(crate) fn decode_row_simd<S: Simd>(
        &self,
        simd: S,
        compressed_padded: &[u8],
        nibble_regs: NibbleSimdRegisters<S>,
        skeleton_regs: SkeletonSimdRegisters<S>,
        alphabet: &Alphabet16,
        dst: &mut [u8],
    ) {
        if skeleton_regs.use_fast_path && compressed_padded.len() >= 16 {
            self.decode_fast_simd(simd, compressed_padded, nibble_regs, skeleton_regs, dst);
        } else {
            self.decode_simd(simd, compressed_padded, nibble_regs, alphabet, dst);
        }
    }

    /// Preloaded-register SIMD decode for `var_len <= 32` and `total_len <= 48` (e.g. 36B UUIDs).
    #[inline(always)]
    fn decode_fast_simd<S: Simd>(
        &self,
        simd: S,
        compressed: &[u8],
        nibble_regs: NibbleSimdRegisters<S>,
        skeleton_regs: SkeletonSimdRegisters<S>,
        dst: &mut [u8],
    ) {
        let packed = u8x16::from_slice(simd, &compressed[0..16]);
        let low_decoded = nibble_regs
            .lut
            .swizzle_dyn(packed & nibble_regs.low_nibble_mask);
        let high_decoded = nibble_regs.lut.swizzle_dyn(packed >> 4);
        let var_chunk0 = low_decoded.zip_low(high_decoded);
        let var_chunk1 = low_decoded.zip_high(high_decoded);
        let required_len = usize::from(skeleton_regs.chunk_count) * 16;
        if dst.len() >= required_len {
            scatter_32var_chunks(var_chunk0, var_chunk1, skeleton_regs, dst);
        } else {
            let mut scratch = [0u8; 64];
            scatter_32var_chunks(var_chunk0, var_chunk1, skeleton_regs, &mut scratch);
            let total_len = usize::from(self.total_len);
            dst[..total_len].copy_from_slice(&scratch[..total_len]);
        }
    }

    /// General pure `fearless_simd` decode of any skeleton-nibble row (`total_len <= 64`).
    #[inline(always)]
    fn decode_simd<S: Simd>(
        &self,
        simd: S,
        compressed_padded: &[u8],
        nibble_regs: NibbleSimdRegisters<S>,
        alphabet: &Alphabet16,
        dst: &mut [u8],
    ) {
        let var_len = usize::from(self.var_len);
        let total_len = usize::from(self.total_len);
        let chunk_count = total_len.div_ceil(16);
        let required_len = chunk_count * 16;

        let mut var_buf = [0u8; 64];
        decode_nibble16_simd(
            simd,
            compressed_padded,
            var_len,
            nibble_regs,
            alphabet,
            &mut var_buf,
        );
        let var_low = u8x32::from_slice(simd, &var_buf[0..32]);
        let var_high = u8x32::from_slice(simd, &var_buf[32..64]);

        let scatter = |out: &mut [u8]| {
            for chunk_idx in 0..chunk_count {
                let source_idx = u8x16::from_slice(simd, &self.output_source_indices[chunk_idx]);
                let (scattered, _) = var_low
                    .concat_swizzle_dyn_precise(var_high, source_idx.combine(source_idx))
                    .split();
                let const_vals = u8x16::from_slice(simd, &self.output_const_values[chunk_idx]);
                (scattered | const_vals).store_slice(&mut out[chunk_idx * 16..chunk_idx * 16 + 16]);
            }
        };
        if dst.len() >= required_len {
            scatter(dst);
        } else {
            let mut scratch = [0u8; 64];
            scatter(&mut scratch);
            dst[..total_len].copy_from_slice(&scratch[..total_len]);
        }
    }
}

#[inline(always)]
fn scatter_32var_chunks<S: Simd>(
    var_chunk0: u8x16<S>,
    var_chunk1: u8x16<S>,
    skeleton_regs: SkeletonSimdRegisters<S>,
    out: &mut [u8],
) {
    (var_chunk0.concat_swizzle_dyn_precise(var_chunk1, skeleton_regs.source_indices[0])
        | skeleton_regs.const_values[0])
        .store_slice(&mut out[0..16]);
    if skeleton_regs.chunk_count >= 2 {
        (var_chunk0.concat_swizzle_dyn_precise(var_chunk1, skeleton_regs.source_indices[1])
            | skeleton_regs.const_values[1])
            .store_slice(&mut out[16..32]);
        if skeleton_regs.chunk_count >= 3 {
            (var_chunk0.concat_swizzle_dyn_precise(var_chunk1, skeleton_regs.source_indices[2])
                | skeleton_regs.const_values[2])
                .store_slice(&mut out[32..48]);
        }
    }
}

/// Pure `fearless_simd` `Nibble16` row decode (`vqtbl1q_u8` + `zip`).
///
/// Requires `compressed.len() >= ceil(decoded_len / 2)` and `dst.len() >= decoded_len`. Padded
/// inputs (`&payload[start..]`, and `dst` with `decoded_len + 32` bytes) keep the whole row on the
/// SIMD path; shorter ones finish with scalar stores.
#[inline(always)]
pub(crate) fn decode_nibble16_simd<S: Simd>(
    simd: S,
    compressed: &[u8],
    decoded_len: usize,
    registers: NibbleSimdRegisters<S>,
    alphabet: &Alphabet16,
    dst: &mut [u8],
) {
    assert!(
        compressed.len() >= decoded_len.div_ceil(2),
        "the packed row holds one nibble per decoded byte"
    );
    assert!(
        dst.len() >= decoded_len,
        "the caller sized dst for the decoded row"
    );
    if decoded_len <= 16 && compressed.len() >= 16 && dst.len() >= 16 {
        let packed = u8x16::from_slice(simd, &compressed[0..16]);
        let low_decoded = registers
            .lut
            .swizzle_dyn(packed & registers.low_nibble_mask);
        let high_decoded = registers.lut.swizzle_dyn(packed >> 4);
        low_decoded
            .zip_low(high_decoded)
            .store_slice(&mut dst[0..16]);
        return;
    }
    if decoded_len <= 32 && compressed.len() >= 16 && dst.len() >= 32 {
        let packed = u8x16::from_slice(simd, &compressed[0..16]);
        let low_decoded = registers
            .lut
            .swizzle_dyn(packed & registers.low_nibble_mask);
        let high_decoded = registers.lut.swizzle_dyn(packed >> 4);
        low_decoded
            .zip_low(high_decoded)
            .store_slice(&mut dst[0..16]);
        low_decoded
            .zip_high(high_decoded)
            .store_slice(&mut dst[16..32]);
        return;
    }
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    while out_pos + 32 <= decoded_len
        && in_pos + 16 <= compressed.len()
        && out_pos + 32 <= dst.len()
    {
        let packed = u8x16::from_slice(simd, &compressed[in_pos..in_pos + 16]);
        let low_decoded = registers
            .lut
            .swizzle_dyn(packed & registers.low_nibble_mask);
        let high_decoded = registers.lut.swizzle_dyn(packed >> 4);
        low_decoded
            .zip_low(high_decoded)
            .store_slice(&mut dst[out_pos..out_pos + 16]);
        low_decoded
            .zip_high(high_decoded)
            .store_slice(&mut dst[out_pos + 16..out_pos + 32]);
        in_pos += 16;
        out_pos += 32;
    }
    if out_pos < decoded_len
        && decoded_len - out_pos <= 16
        && in_pos + 16 <= compressed.len()
        && out_pos + 16 <= dst.len()
    {
        let packed = u8x16::from_slice(simd, &compressed[in_pos..in_pos + 16]);
        let low_decoded = registers
            .lut
            .swizzle_dyn(packed & registers.low_nibble_mask);
        let high_decoded = registers.lut.swizzle_dyn(packed >> 4);
        low_decoded
            .zip_low(high_decoded)
            .store_slice(&mut dst[out_pos..out_pos + 16]);
        return;
    }
    if out_pos < decoded_len
        && decoded_len - out_pos <= 32
        && in_pos + 16 <= compressed.len()
        && out_pos + 32 <= dst.len()
    {
        let packed = u8x16::from_slice(simd, &compressed[in_pos..in_pos + 16]);
        let low_decoded = registers
            .lut
            .swizzle_dyn(packed & registers.low_nibble_mask);
        let high_decoded = registers.lut.swizzle_dyn(packed >> 4);
        low_decoded
            .zip_low(high_decoded)
            .store_slice(&mut dst[out_pos..out_pos + 16]);
        low_decoded
            .zip_high(high_decoded)
            .store_slice(&mut dst[out_pos + 16..out_pos + 32]);
        return;
    }
    while out_pos < decoded_len {
        let byte = compressed[in_pos];
        in_pos += 1;
        dst[out_pos] = alphabet.digit_bytes[usize::from(byte & 0x0F)];
        out_pos += 1;
        if out_pos < decoded_len {
            dst[out_pos] = alphabet.digit_bytes[usize::from(byte >> 4)];
            out_pos += 1;
        }
    }
}

/// Pure `fearless_simd` `Radix64` row decode (`u32x4` bit-scatter + `concat_swizzle_dyn`).
#[inline(always)]
pub(crate) fn decode_radix64_simd<S: Simd>(
    simd: S,
    compressed_padded: &[u8],
    compressed_len: usize,
    decoded_len: usize,
    registers: Radix64SimdRegisters<S>,
    alphabet: &Alphabet64,
    dst: &mut [u8],
) {
    assert!(
        compressed_len <= compressed_padded.len(),
        "the packed row lies inside the padded payload"
    );
    // Debug-only: this runs once per row on the bulk decode path, and always-on it cost ~7%
    // decode throughput on `6_UuidsHashes`. `from_bytes` derives every row's packed offsets
    // from its residual length, so the property holds by construction.
    debug_assert_eq!(
        compressed_len,
        (decoded_len * 6).div_ceil(8),
        "a clean Radix64 row packs six bits per decoded byte"
    );
    assert!(
        dst.len() >= decoded_len,
        "the caller sized dst for the decoded row"
    );
    let shuffle = u8x16::from_slice(
        simd,
        &[0, 1, 2, 16, 3, 4, 5, 16, 6, 7, 8, 16, 9, 10, 11, 16],
    );
    let mask_digit0 = u32x4::splat(simd, 0x0000_003F);
    let mask_digit1 = u32x4::splat(simd, 0x0000_3F00);
    let mask_digit2 = u32x4::splat(simd, 0x003F_0000);
    let mask_digit3 = u32x4::splat(simd, 0x3F00_0000);

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    while out_pos < decoded_len
        && in_pos + RADIX64_LOAD_WINDOW_BYTES <= compressed_padded.len()
        && out_pos + 32 <= dst.len()
    {
        let word0 = u8x16::from_slice(simd, &compressed_padded[in_pos..in_pos + 16])
            .swizzle_dyn_precise(shuffle)
            .bitcast::<u32x4<S>>();
        let word1 = u8x16::from_slice(
            simd,
            &compressed_padded[in_pos + 12..in_pos + RADIX64_LOAD_WINDOW_BYTES],
        )
        .swizzle_dyn_precise(shuffle)
        .bitcast::<u32x4<S>>();
        let indices0 = ((word0 & mask_digit0)
            | ((word0 << 2) & mask_digit1)
            | ((word0 << 4) & mask_digit2)
            | ((word0 << 6) & mask_digit3))
            .to_bytes();
        let indices1 = ((word1 & mask_digit0)
            | ((word1 << 2) & mask_digit1)
            | ((word1 << 4) & mask_digit2)
            | ((word1 << 6) & mask_digit3))
            .to_bytes();
        registers
            .low_half
            .concat_swizzle_dyn(registers.high_half, indices0.combine(indices1))
            .store_slice(&mut dst[out_pos..out_pos + 32]);
        in_pos += 24;
        out_pos += 32;
    }
    while out_pos < decoded_len
        && in_pos + 16 <= compressed_padded.len()
        && out_pos + 16 <= dst.len()
    {
        let word0 = u8x16::from_slice(simd, &compressed_padded[in_pos..in_pos + 16])
            .swizzle_dyn_precise(shuffle)
            .bitcast::<u32x4<S>>();
        let indices0 = ((word0 & mask_digit0)
            | ((word0 << 2) & mask_digit1)
            | ((word0 << 4) & mask_digit2)
            | ((word0 << 6) & mask_digit3))
            .to_bytes();
        let (out16, _) = registers
            .low_half
            .concat_swizzle_dyn(registers.high_half, indices0.combine(indices0))
            .split();
        out16.store_slice(&mut dst[out_pos..out_pos + 16]);
        in_pos += 12;
        out_pos += 16;
    }
    if out_pos < decoded_len {
        // The scalar tail needs six packed bits per remaining byte; fewer would silently decode
        // missing input as digit 0. Checked once per row, not per byte.
        assert!(
            in_pos * 8 + (decoded_len - out_pos) * 6 <= compressed_len * 8,
            "the packed row holds six bits for every byte the tail decodes"
        );
    }
    let mut bit_buf = 0u32;
    let mut bits_buffered = 0u32;
    while out_pos < decoded_len {
        while bits_buffered < 6 && in_pos < compressed_len {
            bit_buf |= u32::from(compressed_padded[in_pos]) << bits_buffered;
            bits_buffered += 8;
            in_pos += 1;
        }
        dst[out_pos] = alphabet.digit_bytes[(bit_buf & 0x3F) as usize];
        bit_buf >>= 6;
        bits_buffered -= 6;
        out_pos += 1;
    }
}
