//! Preloaded-register `fearless_simd` decoders for `Nibble16`, `SkeletonNibble16`, and `Radix64`.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32, u32x4};

use super::{Alphabet16, Alphabet64, NIBBLE_DIGIT_MASK, PackedAlphabet, SkeletonTemplate};
use crate::config::RESIDUAL_PADDING_BYTES;

/// Packed bytes the 32-digit `Radix64` SIMD step reads from `input_offset`: two 16-byte loads at
/// `input_offset` and `input_offset + 12`.
const RADIX64_LOAD_WINDOW_BYTES: usize = 12 + 16;
// Padding lets every row's last full SIMD step stay in the payload.
const _: () = assert!(RESIDUAL_PADDING_BYTES >= RADIX64_LOAD_WINDOW_BYTES);
const _: () = assert!(RESIDUAL_PADDING_BYTES >= 16);

/// Preloaded `fearless_simd` LUT registers for hot `Nibble16` / `SkeletonNibble16` loops.
#[derive(Clone, Copy)]
pub(crate) struct NibbleSimdRegisters<S: Simd> {
    lut: u8x16<S>,
    low_nibble_mask: u8x16<S>,
}

impl<S: Simd> NibbleSimdRegisters<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, alphabet: &Alphabet16) -> Self {
        Self {
            lut: u8x16::from_slice(simd, &alphabet.digit_bytes),
            low_nibble_mask: u8x16::splat(simd, NIBBLE_DIGIT_MASK),
        }
    }

    /// Decode 16 packed bytes (32 nibbles, low nibble first) into decoded bytes `0..16` and
    /// `16..32`. A caller that stores only the first half lets the second fold away.
    #[inline(always)]
    fn unpack(self, packed: u8x16<S>) -> (u8x16<S>, u8x16<S>) {
        let low_decoded = self.lut.swizzle_dyn(packed & self.low_nibble_mask);
        let high_decoded = self.lut.swizzle_dyn(packed >> 4);
        (
            low_decoded.zip_low(high_decoded),
            low_decoded.zip_high(high_decoded),
        )
    }

    /// The alphabet's 16 digit bytes (`lut` is loaded from them), for scalar tails.
    #[inline(always)]
    fn digit_bytes(self) -> [u8; 16] {
        let mut digit_bytes = [0u8; 16];
        self.lut.store_slice(&mut digit_bytes);
        digit_bytes
    }
}

/// Preloaded `fearless_simd` LUT registers for hot `Radix64` loops.
#[derive(Clone, Copy)]
pub(crate) struct Radix64SimdRegisters<S: Simd> {
    low_half: u8x32<S>,
    high_half: u8x32<S>,
    unpack: Radix64Unpack<S>,
}

impl<S: Simd> Radix64SimdRegisters<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, alphabet: &Alphabet64) -> Self {
        Self {
            low_half: u8x32::from_slice(simd, &alphabet.digit_bytes[0..32]),
            high_half: u8x32::from_slice(simd, &alphabet.digit_bytes[32..64]),
            unpack: Radix64Unpack::new(simd),
        }
    }
}

/// Preloaded `SkeletonNibble16` scatter registers for `<= 48B` templates with `<= 32` variable
/// bytes.
#[derive(Clone, Copy)]
pub(crate) struct SkeletonSimdRegisters<S: Simd> {
    use_fast_path: bool,
    /// 16-byte output chunks per row (`total_len.div_ceil(16) <= 4`).
    chunk_count: u8,
    source_indices: [u8x16<S>; 3],
    constant_values: [u8x16<S>; 3],
}

impl<S: Simd> SkeletonSimdRegisters<S> {
    #[inline(always)]
    pub(crate) const fn uses_fast_path(&self) -> bool {
        self.use_fast_path
    }

    #[inline(always)]
    pub(crate) fn load(simd: S, skeleton: &SkeletonTemplate) -> Self {
        Self {
            use_fast_path: skeleton.variable_len <= 32 && skeleton.total_len <= 48,
            chunk_count: skeleton.total_len.div_ceil(16),
            source_indices: [
                u8x16::from_slice(simd, &skeleton.output_source_indices[0]),
                u8x16::from_slice(simd, &skeleton.output_source_indices[1]),
                u8x16::from_slice(simd, &skeleton.output_source_indices[2]),
            ],
            constant_values: [
                u8x16::from_slice(simd, &skeleton.output_constant_values[0]),
                u8x16::from_slice(simd, &skeleton.output_constant_values[1]),
                u8x16::from_slice(simd, &skeleton.output_constant_values[2]),
            ],
        }
    }
}

impl SkeletonTemplate {
    /// Scalar `SkeletonNibble16` row decode using `alphabet.digit_bytes` (no SIMD dispatch).
    #[inline(always)]
    pub(crate) fn decode_row_scalar(
        &self,
        compressed: &[u8],
        alphabet: &Alphabet16,
        target: &mut [u8],
    ) {
        let total_len = usize::from(self.total_len);
        let variable_len = usize::from(self.variable_len);
        assert!(
            compressed.len() >= variable_len.div_ceil(2),
            "the packed skeleton row holds one nibble per variable byte"
        );
        assert!(
            target.len() >= total_len,
            "the caller sized target for the decoded skeleton row"
        );
        target[..total_len].copy_from_slice(&self.template_bytes[..total_len]);
        let digit_bytes = &alphabet.digit_bytes;
        let mut input_offset = 0usize;
        let mut var_index = 0usize;
        while var_index < variable_len {
            let byte = compressed[input_offset];
            input_offset += 1;
            target[usize::from(self.variable_positions[var_index])] =
                digit_bytes[usize::from(byte & NIBBLE_DIGIT_MASK)];
            var_index += 1;
            if var_index < variable_len {
                target[usize::from(self.variable_positions[var_index])] =
                    digit_bytes[usize::from(byte >> 4)];
                var_index += 1;
            }
        }
    }

    /// Unified pure `fearless_simd` row decoder taking padded `compressed_padded`
    /// (`&payload[start..]`).
    ///
    /// Dispatches to the preloaded-register fast scatter path when
    /// `skeleton_registers.use_fast_path` (`variable_len <= 32` and `total_len <= 48`, e.g. UUIDs
    /// and ISO timestamps) and falls back to the general 64B SIMD scatter path otherwise — always
    /// passing the padded payload slice so `variable_len <= 30` never drops to the scalar nibble
    /// loop.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn decode_row_simd<S: Simd>(
        &self,
        simd: S,
        compressed_padded: &[u8],
        nibble_registers: NibbleSimdRegisters<S>,
        skeleton_registers: SkeletonSimdRegisters<S>,
        target: &mut [u8],
    ) {
        if skeleton_registers.use_fast_path && compressed_padded.len() >= 16 {
            self.decode_fast_simd(
                simd,
                compressed_padded,
                nibble_registers,
                skeleton_registers,
                target,
            );
        } else {
            self.decode_simd(simd, compressed_padded, nibble_registers, target);
        }
    }

    /// Preloaded-register SIMD decode for `variable_len <= 32` and `total_len <= 48` (e.g. 36B
    /// UUIDs). Callers must pass `compressed` with `>= 16` readable bytes (guaranteed by
    /// `SIMD_SLOP` / padded-tail helpers).
    #[inline(always)]
    pub(crate) fn decode_fast_simd<S: Simd>(
        &self,
        simd: S,
        compressed: &[u8],
        nibble_registers: NibbleSimdRegisters<S>,
        skeleton_registers: SkeletonSimdRegisters<S>,
        target: &mut [u8],
    ) {
        let (variable_chunk0, variable_chunk1) =
            nibble_registers.unpack(u8x16::from_slice(simd, &compressed[0..16]));
        let required_len = usize::from(skeleton_registers.chunk_count) * 16;
        if target.len() >= required_len {
            scatter_32var_chunks(variable_chunk0, variable_chunk1, skeleton_registers, target);
        } else {
            let mut scratch = [0u8; 64];
            scatter_32var_chunks(
                variable_chunk0,
                variable_chunk1,
                skeleton_registers,
                &mut scratch,
            );
            let total_len = usize::from(self.total_len);
            target[..total_len].copy_from_slice(&scratch[..total_len]);
        }
    }

    /// General pure `fearless_simd` decode of any skeleton-nibble row (`total_len <= 64`).
    #[inline(always)]
    pub(crate) fn decode_simd<S: Simd>(
        &self,
        simd: S,
        compressed_padded: &[u8],
        nibble_registers: NibbleSimdRegisters<S>,
        target: &mut [u8],
    ) {
        let variable_len = usize::from(self.variable_len);
        let total_len = usize::from(self.total_len);
        let chunk_count = total_len.div_ceil(16);
        let required_len = chunk_count * 16;

        let mut variable_buffer = [0u8; 64];
        decode_nibble16_simd(
            simd,
            compressed_padded,
            variable_len,
            nibble_registers,
            &mut variable_buffer,
        );
        let v0 = u8x16::from_slice(simd, &variable_buffer[0..16]);
        let v1 = u8x16::from_slice(simd, &variable_buffer[16..32]);
        let v2 = u8x16::from_slice(simd, &variable_buffer[32..48]);
        let v3 = u8x16::from_slice(simd, &variable_buffer[48..64]);
        let offset32 = u8x16::splat(simd, 32);

        let scatter = |out: &mut [u8]| {
            for chunk_index in 0..chunk_count {
                let source_index =
                    u8x16::from_slice(simd, &self.output_source_indices[chunk_index]);
                // Two 16B `concat_swizzle_dyn_precise` lookups cover all 64 variable positions
                // without a 32B `u8x32` split:
                // - `idx in 0..32`: low returns `variable_buffer[idx]`, high sees `idx - 32 >= 224` -> 0.
                // - `idx in 32..64`: low sees `idx >= 32` -> 0, high returns `variable_buffer[idx]`.
                // - `idx == 64` (constant/tail sentinel): low sees `64 >= 32` -> 0, high sees `32 >= 32` -> 0.
                let scattered = v0.concat_swizzle_dyn_precise(v1, source_index)
                    | v2.concat_swizzle_dyn_precise(v3, source_index - offset32);
                let constant_values =
                    u8x16::from_slice(simd, &self.output_constant_values[chunk_index]);
                (scattered | constant_values)
                    .store_slice(&mut out[chunk_index * 16..chunk_index * 16 + 16]);
            }
        };
        if target.len() >= required_len {
            scatter(target);
        } else {
            let mut scratch = [0u8; 64];
            scatter(&mut scratch);
            target[..total_len].copy_from_slice(&scratch[..total_len]);
        }
    }
}

#[inline(always)]
fn scatter_32var_chunks<S: Simd>(
    variable_chunk0: u8x16<S>,
    variable_chunk1: u8x16<S>,
    skeleton_registers: SkeletonSimdRegisters<S>,
    out: &mut [u8],
) {
    (variable_chunk0
        .concat_swizzle_dyn_precise(variable_chunk1, skeleton_registers.source_indices[0])
        | skeleton_registers.constant_values[0])
        .store_slice(&mut out[0..16]);
    if skeleton_registers.chunk_count >= 2 {
        (variable_chunk0
            .concat_swizzle_dyn_precise(variable_chunk1, skeleton_registers.source_indices[1])
            | skeleton_registers.constant_values[1])
            .store_slice(&mut out[16..32]);
        if skeleton_registers.chunk_count >= 3 {
            (variable_chunk0
                .concat_swizzle_dyn_precise(variable_chunk1, skeleton_registers.source_indices[2])
                | skeleton_registers.constant_values[2])
                .store_slice(&mut out[32..48]);
        }
    }
}

/// Scalar `Nibble16` row decode using `alphabet.digit_bytes` (no SIMD dispatch).
#[inline(always)]
pub(crate) fn decode_nibble16_scalar(
    compressed: &[u8],
    decoded_len: usize,
    alphabet: &Alphabet16,
    target: &mut [u8],
) {
    assert!(
        compressed.len() >= decoded_len.div_ceil(2),
        "the packed row holds one nibble per decoded byte"
    );
    assert!(
        target.len() >= decoded_len,
        "the caller sized target for the decoded row"
    );
    let digit_bytes = &alphabet.digit_bytes;
    let mut input_offset = 0usize;
    let mut out_offset = 0usize;
    while out_offset < decoded_len {
        let byte = compressed[input_offset];
        input_offset += 1;
        target[out_offset] = digit_bytes[usize::from(byte & NIBBLE_DIGIT_MASK)];
        out_offset += 1;
        if out_offset < decoded_len {
            target[out_offset] = digit_bytes[usize::from(byte >> 4)];
            out_offset += 1;
        }
    }
}

/// Pure `fearless_simd` `Nibble16` row decode (`vqtbl1q_u8` + `zip`).
///
/// Requires `compressed.len() >= ceil(decoded_len / 2)` and `target.len() >= decoded_len`. Padded
/// inputs (`&payload[start..]`, and `target` with `decoded_len + 32` bytes) keep the whole row on
/// the SIMD path; shorter ones finish with scalar stores.
#[inline(always)]
pub(crate) fn decode_nibble16_simd<S: Simd>(
    simd: S,
    compressed: &[u8],
    decoded_len: usize,
    registers: NibbleSimdRegisters<S>,
    target: &mut [u8],
) {
    assert!(
        compressed.len() >= decoded_len.div_ceil(2),
        "the packed row holds one nibble per decoded byte"
    );
    assert!(
        target.len() >= decoded_len,
        "the caller sized target for the decoded row"
    );
    // The SIMD paths load 16 packed bytes and store 16 or 32 output bytes, past the row's end on
    // a short row, so each also checks that both buffers have that much room (padding).
    // Single-row callers may pass unpadded buffers, which take the scalar tail.
    if decoded_len <= 16 && compressed.len() >= 16 && target.len() >= 16 {
        let (first, _) = registers.unpack(u8x16::from_slice(simd, &compressed[0..16]));
        first.store_slice(&mut target[0..16]);
        return;
    }
    if decoded_len <= 32 && compressed.len() >= 16 && target.len() >= 32 {
        let (first, second) = registers.unpack(u8x16::from_slice(simd, &compressed[0..16]));
        first.store_slice(&mut target[0..16]);
        second.store_slice(&mut target[16..32]);
        return;
    }
    let mut input_offset = 0usize;
    let mut out_offset = 0usize;
    // Full 32-byte steps stay inside the row, so the asserts above already imply the two capacity
    // terms. They stay because they let the slices below skip bounds checks: looping on
    // `decoded_len` alone cost `lt` 8-14% on `3_UnsortedUrls` and `5_NaturalText` via layout.
    while out_offset + 32 <= decoded_len
        && input_offset + 16 <= compressed.len()
        && out_offset + 32 <= target.len()
    {
        let packed = u8x16::from_slice(simd, &compressed[input_offset..input_offset + 16]);
        let (first, second) = registers.unpack(packed);
        first.store_slice(&mut target[out_offset..out_offset + 16]);
        second.store_slice(&mut target[out_offset + 16..out_offset + 32]);
        input_offset += 16;
        out_offset += 32;
    }
    if out_offset < decoded_len
        && decoded_len - out_offset <= 16
        && input_offset + 16 <= compressed.len()
        && out_offset + 16 <= target.len()
    {
        let packed = u8x16::from_slice(simd, &compressed[input_offset..input_offset + 16]);
        let (first, _) = registers.unpack(packed);
        first.store_slice(&mut target[out_offset..out_offset + 16]);
        return;
    }
    if out_offset < decoded_len
        && decoded_len - out_offset <= 32
        && input_offset + 16 <= compressed.len()
        && out_offset + 32 <= target.len()
    {
        let packed = u8x16::from_slice(simd, &compressed[input_offset..input_offset + 16]);
        let (first, second) = registers.unpack(packed);
        first.store_slice(&mut target[out_offset..out_offset + 16]);
        second.store_slice(&mut target[out_offset + 16..out_offset + 32]);
        return;
    }
    if out_offset < decoded_len {
        let digit_bytes = registers.digit_bytes();
        while out_offset < decoded_len {
            let byte = compressed[input_offset];
            input_offset += 1;
            target[out_offset] = digit_bytes[usize::from(byte & NIBBLE_DIGIT_MASK)];
            out_offset += 1;
            if out_offset < decoded_len {
                target[out_offset] = digit_bytes[usize::from(byte >> 4)];
                out_offset += 1;
            }
        }
    }
}

/// Pure `fearless_simd` `Radix64` row decode (`u32x4` bit-scatter + `concat_swizzle_dyn`).
#[inline(always)]
pub(crate) fn decode_radix64_simd<S: Simd>(
    payload: &[u8],
    packed: Range<usize>,
    decoded_len: usize,
    registers: Radix64SimdRegisters<S>,
    alphabet: &Alphabet64,
    target: &mut [u8],
) {
    let compressed_len = packed.len();
    let compressed_padded = &payload[packed.start..];
    assert!(
        compressed_len <= compressed_padded.len(),
        "the packed row lies inside the padded payload"
    );
    // Debug-only: this runs once per row on the bulk decode path; always-on, the check (or
    // deriving the packed length from `decoded_len` instead of taking `packed`) cost 3-7%
    // decode throughput on `6_UuidsHashes`. `from_bytes` derives every row's packed offsets
    // from its residual length, so the property holds by construction.
    debug_assert_eq!(
        compressed_len,
        Alphabet64::packed_len(decoded_len),
        "a clean Radix64 row packs six bits per decoded byte"
    );
    assert!(
        target.len() >= decoded_len,
        "the caller sized target for the decoded row"
    );
    let unpack = registers.unpack;

    let mut input_offset = 0usize;
    let mut out_offset = 0usize;
    // Both SIMD loops over-read the packed row and over-write the target past the row's end, so
    // each step also needs that much room in both buffers. Single-row callers may pass an unpadded
    // target, so there is no capacity to assert up front; the scalar tail finishes the row.
    while out_offset < decoded_len
        && input_offset + RADIX64_LOAD_WINDOW_BYTES <= compressed_padded.len()
        && out_offset + 32 <= target.len()
    {
        let indices0 = unpack.indices(&compressed_padded[input_offset..input_offset + 16]);
        let indices1 = unpack.indices(
            &compressed_padded[input_offset + 12..input_offset + RADIX64_LOAD_WINDOW_BYTES],
        );
        registers
            .low_half
            .concat_swizzle_dyn(registers.high_half, indices0.combine(indices1))
            .store_slice(&mut target[out_offset..out_offset + 32]);
        input_offset += 24;
        out_offset += 32;
    }
    while out_offset < decoded_len
        && input_offset + 16 <= compressed_padded.len()
        && out_offset + 16 <= target.len()
    {
        let indices0 = unpack.indices(&compressed_padded[input_offset..input_offset + 16]);
        // Direct 16B 64-entry LUT lookup (`0..32` | `32..64`) avoids computing and discarding a
        // duplicate upper 16B lane via 32B `concat_swizzle_dyn`.
        let (lut0, lut1) = registers.low_half.split();
        let (lut2, lut3) = registers.high_half.split();
        let lo = lut0.concat_swizzle_dyn_precise(lut1, indices0);
        let hi = lut2.concat_swizzle_dyn_precise(lut3, indices0 - u8x16::splat(indices0.simd, 32));
        (lo | hi).store_slice(&mut target[out_offset..out_offset + 16]);
        input_offset += 12;
        out_offset += 16;
    }
    if out_offset < decoded_len {
        // The scalar tail needs six packed bits per remaining byte; fewer would silently decode
        // missing input as digit 0. Checked once per row, not per byte.
        assert!(
            input_offset * 8 + (decoded_len - out_offset) * 6 <= compressed_len * 8,
            "the packed row holds six bits for every byte the tail decodes"
        );
        decode_radix64_simd_tail(
            &compressed_padded[input_offset..compressed_len],
            alphabet,
            &mut target[out_offset..decoded_len],
        );
    }
}

/// Scalar `Radix64` row decode: decodes `decoded_len` digits, six bits each, from `packed`
/// (no SIMD dispatch).
#[inline(always)]
pub(crate) fn decode_radix64_scalar(
    packed: &[u8],
    decoded_len: usize,
    alphabet: &Alphabet64,
    target: &mut [u8],
) {
    assert!(
        decoded_len * 6 <= packed.len() * 8,
        "the packed row holds six bits for every byte decoded"
    );
    assert!(
        target.len() >= decoded_len,
        "the caller sized target for the decoded row"
    );
    decode_radix64_simd_tail(packed, alphabet, &mut target[..decoded_len]);
}

/// Scalar `Radix64` tail: decodes `target.len()` digits, six bits each, from `packed`.
#[inline(always)]
fn decode_radix64_simd_tail(packed: &[u8], alphabet: &Alphabet64, target: &mut [u8]) {
    let mut bit_buffer = 0u32;
    let mut bits_buffered = 0u32;
    let mut input_offset = 0usize;
    for out in target {
        while bits_buffered < 6 && input_offset < packed.len() {
            bit_buffer |= u32::from(packed[input_offset]) << bits_buffered;
            bits_buffered += 8;
            input_offset += 1;
        }
        *out = alphabet.digit_bytes[(bit_buffer & 0x3F) as usize];
        bit_buffer >>= 6;
        bits_buffered -= 6;
    }
}

/// Unpacks a 16-byte load window's first twelve packed `Radix64` bytes (sixteen 6-bit digits)
/// into sixteen digit indices.
#[derive(Clone, Copy)]
pub(crate) struct Radix64Unpack<S: Simd> {
    shuffle: u8x16<S>,
    mask_digit0: u32x4<S>,
    mask_digit1: u32x4<S>,
    mask_digit2: u32x4<S>,
    mask_digit3: u32x4<S>,
}

impl<S: Simd> Radix64Unpack<S> {
    #[inline(always)]
    pub(crate) fn new(simd: S) -> Self {
        Self {
            // Lane 3 of each `u32` is shifted/masked out by `mask_digit0..3`, so index `0` avoids
            // out-of-range zeroing (`swizzle_dyn_precise`) on x86_64 AVX2/AVX-512.
            shuffle: u8x16::from_slice(simd, &[0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0]),
            mask_digit0: u32x4::splat(simd, 0x0000_003F),
            mask_digit1: u32x4::splat(simd, 0x0000_3F00),
            mask_digit2: u32x4::splat(simd, 0x003F_0000),
            mask_digit3: u32x4::splat(simd, 0x3F00_0000),
        }
    }

    #[inline(always)]
    pub(crate) fn indices(self, window: &[u8]) -> u8x16<S> {
        let word = u8x16::from_slice(self.shuffle.simd, window)
            .swizzle_dyn(self.shuffle)
            .bitcast::<u32x4<S>>();
        ((word & self.mask_digit0)
            | ((word << 2) & self.mask_digit1)
            | ((word << 4) & self.mask_digit2)
            | ((word << 6) & self.mask_digit3))
            .to_bytes()
    }
}
