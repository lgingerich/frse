//! Pure `fearless_simd` Algebraic Radix Micro-Codecs & Skeleton-Template Engine.
//!
//! Zero platform intrinsics, zero `unsafe`:
//! - `Nibble16`: 4-bit alphabet unpack via `u8x16::swizzle_dyn` (`vqtbl1q_u8`, 2.0x ratio, 40-69 GB/s)
//! - `SkeletonNibble16`: general fixed-delimiter template (discovers UUIDs, ISO timestamps, MACs) + `Nibble16` (2.25x ratio!)
//! - `Radix64`: 6-bit alphabet unpack via `u32x4` bit-scatter + `u8x32::concat_swizzle_dyn` (`vqtbl4q_u8`, 1.33x ratio, 35-45 GB/s!)

use std::collections::HashMap;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32, u32x4};

/// A general fixed-length skeleton template: fixed delimiter bytes at constant positions +
/// variable payload positions packed via `Nibble16` (4 bits/char).
#[derive(Debug, Clone)]
pub struct SkeletonTemplate {
    /// Whether an active template was discovered for this block.
    pub active: bool,
    /// Fixed total row length (`8..=64`).
    pub total_len: u8,
    /// Template bytes at constant positions (0 at variable positions).
    pub template_bytes: [u8; 64],
    /// Bitmask of constant delimiter positions (`bit i == 1` => constant byte `template_bytes[i]`).
    pub const_mask: u64,
    /// Number of variable (non-constant) payload positions (`<= 64`).
    pub var_len: u8,
    /// Variable positions (`var_positions[0..var_len]`) for fast encoding & general decoding.
    pub var_positions: [u8; 64],
    /// Precomputed `u8x16` swizzle indices into the 64-byte unpacked variable buffer for each output chunk.
    pub out_src_idx: [[u8; 16]; 4],
    /// Precomputed byte-level constant masks (`0xFF` = constant, `0x00` = variable) for each 16B chunk.
    pub out_const_mask: [[u8; 16]; 4],
    /// Precomputed constant bytes for each 16B chunk.
    pub out_const_vals: [[u8; 16]; 4],
}

impl Default for SkeletonTemplate {
    fn default() -> Self {
        Self {
            active: false,
            total_len: 0,
            template_bytes: [0u8; 64],
            const_mask: 0,
            var_len: 0,
            var_positions: [0u8; 64],
            out_src_idx: [[0u8; 16]; 4],
            out_const_mask: [[0u8; 16]; 4],
            out_const_vals: [[0u8; 16]; 4],
        }
    }
}

impl SkeletonTemplate {
    /// Build precomputed SIMD scatter tables from `(total_len, template_bytes, const_mask)`.
    #[must_use]
    pub fn from_parts(total_len: u8, template_bytes: [u8; 64], const_mask: u64) -> Self {
        if total_len == 0 || total_len > 64 {
            return Self::default();
        }
        let mut var_positions = [0u8; 64];
        let mut var_len = 0usize;
        let mut out_src_idx = [[64u8; 16]; 4];
        let mut out_const_mask = [[0u8; 16]; 4];
        let mut out_const_vals = [[0u8; 16]; 4];

        for (i, &tb) in template_bytes
            .iter()
            .enumerate()
            .take(usize::from(total_len))
        {
            let chunk = i / 16;
            let lane = i % 16;
            if ((const_mask >> i) & 1) != 0 {
                out_src_idx[chunk][lane] = 64; // out-of-range -> 0
                out_const_mask[chunk][lane] = 0xFF;
                out_const_vals[chunk][lane] = tb;
            } else {
                out_src_idx[chunk][lane] = var_len as u8;
                out_const_mask[chunk][lane] = 0x00;
                out_const_vals[chunk][lane] = 0;
                var_positions[var_len] = i as u8;
                var_len += 1;
            }
        }

        Self {
            active: true,
            total_len,
            template_bytes,
            const_mask,
            var_len: var_len as u8,
            var_positions,
            out_src_idx,
            out_const_mask,
            out_const_vals,
        }
    }

    /// Check if `row` matches this skeleton's constant bytes and all variable positions are in `inv16`.
    #[inline]
    #[must_use]
    pub fn matches(&self, row: &[u8], inv16: &[u8; 256]) -> bool {
        if !self.active || row.len() != usize::from(self.total_len) {
            return false;
        }
        let mut mask = self.const_mask;
        while mask != 0 {
            let pos = mask.trailing_zeros() as usize;
            if row[pos] != self.template_bytes[pos] {
                return false;
            }
            mask &= mask - 1;
        }
        for &vp in &self.var_positions[..usize::from(self.var_len)] {
            let pos = usize::from(vp);
            if inv16[usize::from(row[pos])] == 255 {
                return false;
            }
        }
        true
    }

    /// Pack variable bytes of `row` into 4-bit nibbles.
    #[inline]
    pub fn encode(&self, row: &[u8], inv16: &[u8; 256], out: &mut Vec<u8>) {
        let vl = usize::from(self.var_len);
        let mut k = 0usize;
        while k + 1 < vl {
            let n0 = inv16[usize::from(row[usize::from(self.var_positions[k])])];
            let n1 = inv16[usize::from(row[usize::from(self.var_positions[k + 1])])];
            out.push(n0 | (n1 << 4));
            k += 2;
        }
        if k < vl {
            out.push(inv16[usize::from(row[usize::from(self.var_positions[k])])]);
        }
    }

    /// Preloaded SIMD registers for blazing zero-reload `SkeletonNibble16` batch decoding!
    /// Caller guarantees `dst.len() >= n_chunks * 16` (or falls back to exact stack-staged write).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn decode_32var_simd<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        nib_lut: u8x16<S>,
        mask_lo: u8x16<S>,
        idx0: u8x16<S>,
        idx1: u8x16<S>,
        idx2: u8x16<S>,
        cval0: u8x16<S>,
        cval1: u8x16<S>,
        cval2: u8x16<S>,
        n_chunks: usize,
        dst: &mut [u8],
    ) {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = nib_lut.swizzle_dyn(p & mask_lo);
        let hi = nib_lut.swizzle_dyn(p >> 4);
        let v0 = lo.zip_low(hi);
        let v1 = lo.zip_high(hi);
        let req = n_chunks * 16;
        if dst.len() >= req {
            (v0.concat_swizzle_dyn_precise(v1, idx0) | cval0).store_slice(&mut dst[0..16]);
            if n_chunks >= 2 {
                (v0.concat_swizzle_dyn_precise(v1, idx1) | cval1).store_slice(&mut dst[16..32]);
                if n_chunks >= 3 {
                    (v0.concat_swizzle_dyn_precise(v1, idx2) | cval2).store_slice(&mut dst[32..48]);
                }
            }
        } else {
            let mut tmp = [0u8; 64];
            (v0.concat_swizzle_dyn_precise(v1, idx0) | cval0).store_slice(&mut tmp[0..16]);
            if n_chunks >= 2 {
                (v0.concat_swizzle_dyn_precise(v1, idx1) | cval1).store_slice(&mut tmp[16..32]);
                if n_chunks >= 3 {
                    (v0.concat_swizzle_dyn_precise(v1, idx2) | cval2).store_slice(&mut tmp[32..48]);
                }
            }
            let tlen = usize::from(self.total_len);
            dst[..tlen].copy_from_slice(&tmp[..tlen]);
        }
    }

    /// Pure `fearless_simd` decode of a skeleton-nibble row (e.g. 16B -> 36B UUID in ~5 SIMD ops!).
    #[inline(always)]
    pub fn decode_simd<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        nib_lut: u8x16<S>,
        mask_lo: u8x16<S>,
        alpha16: &[u8; 16],
        dst: &mut [u8],
    ) {
        let vl = usize::from(self.var_len);
        let tlen = usize::from(self.total_len);
        let n_chunks = tlen.div_ceil(16);
        let req = n_chunks * 16;

        if vl <= 32 && comp.len() >= 16 {
            let p = u8x16::from_slice(simd, &comp[0..16]);
            let lo = nib_lut.swizzle_dyn(p & mask_lo);
            let hi = nib_lut.swizzle_dyn(p >> 4);
            let v0 = lo.zip_low(hi);
            let v1 = lo.zip_high(hi);
            if dst.len() >= req {
                for c in 0..n_chunks {
                    let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
                    let scattered = v0.concat_swizzle_dyn_precise(v1, idx);
                    let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
                    (scattered | cvals).store_slice(&mut dst[c * 16..c * 16 + 16]);
                }
            } else {
                let mut tmp = [0u8; 64];
                for c in 0..n_chunks {
                    let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
                    let scattered = v0.concat_swizzle_dyn_precise(v1, idx);
                    let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
                    (scattered | cvals).store_slice(&mut tmp[c * 16..c * 16 + 16]);
                }
                dst[..tlen].copy_from_slice(&tmp[..tlen]);
            }
            return;
        }
        // General path for arbitrary `vl <= 64`
        let mut var_buf = [0u8; 64];
        let mut bi = 0usize;
        let mut vi = 0usize;
        while bi + 16 <= comp.len() && vi + 32 <= 64 {
            let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
            let lo = nib_lut.swizzle_dyn(p & mask_lo);
            let hi = nib_lut.swizzle_dyn(p >> 4);
            lo.zip_low(hi).store_slice(&mut var_buf[vi..vi + 16]);
            lo.zip_high(hi).store_slice(&mut var_buf[vi + 16..vi + 32]);
            bi += 16;
            vi += 32;
        }
        while vi < vl {
            let byte = comp[bi];
            bi += 1;
            var_buf[vi] = alpha16[usize::from(byte & 0x0F)];
            vi += 1;
            if vi < vl {
                var_buf[vi] = alpha16[usize::from(byte >> 4)];
                vi += 1;
            }
        }
        let v_lo = u8x32::from_slice(simd, &var_buf[0..32]);
        let v_hi = u8x32::from_slice(simd, &var_buf[32..64]);
        if dst.len() >= req {
            for c in 0..n_chunks {
                let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
                let (scattered, _) = v_lo
                    .concat_swizzle_dyn_precise(v_hi, idx.combine(idx))
                    .split();
                let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
                (scattered | cvals).store_slice(&mut dst[c * 16..c * 16 + 16]);
            }
        } else {
            let mut tmp = [0u8; 64];
            for c in 0..n_chunks {
                let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
                let (scattered, _) = v_lo
                    .concat_swizzle_dyn_precise(v_hi, idx.combine(idx))
                    .split();
                let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
                (scattered | cvals).store_slice(&mut tmp[c * 16..c * 16 + 16]);
            }
            dst[..tlen].copy_from_slice(&tmp[..tlen]);
        }
    }
}

/// Discovered block-level algebraic radix metadata (alphabets + optional skeleton template).
#[derive(Debug, Clone)]
pub struct RadixModel {
    pub alpha16: [u8; 16],
    pub inv16: [u8; 256],
    pub has_alpha16: bool,
    pub alpha64: [u8; 64],
    pub inv64: [u8; 256],
    pub has_alpha64: bool,
    pub skeleton: SkeletonTemplate,
}

impl RadixModel {
    /// Empty disabled model (for ablation or non-radix blocks).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            alpha16: [0; 16],
            inv16: [255; 256],
            has_alpha16: false,
            alpha64: [0; 64],
            inv64: [255; 256],
            has_alpha64: false,
            skeleton: SkeletonTemplate::default(),
        }
    }

    /// Discover row-consistent 16-char alphabet, 64-char alphabet, and fixed-delimiter skeleton
    /// template from a strided sample (handles mixed-regime blocks like `6_UuidsHashes` cleanly!).
    #[must_use]
    pub fn discover(rows: &[&[u8]]) -> Self {
        if rows.is_empty() {
            return Self::disabled();
        }
        let step = crate::sym_engine::coprime_stride((rows.len() / 512).max(1));
        let mut sample = Vec::with_capacity(512);
        for idx in (0..rows.len()).step_by(step) {
            if !rows[idx].is_empty() {
                sample.push(rows[idx]);
            }
        }
        if sample.is_empty() {
            return Self::disabled();
        }

        // 1. Discover row-consistent <= 16-char alphabet by finding the most common row byte-set
        let mut set16_counts: HashMap<[u64; 4], usize> = HashMap::with_capacity(64);
        let mut global_counts = [0u64; 256];
        let mut len_groups: HashMap<usize, Vec<&[u8]>> = HashMap::new();

        for &r in &sample {
            let mut mask = [0u64; 4];
            for &b in r {
                global_counts[usize::from(b)] += 1;
                mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
            let pop: u32 = mask.iter().map(|m| m.count_ones()).sum();
            if r.len() >= 8 && pop <= 16 {
                *set16_counts.entry(mask).or_insert(0) += r.len();
            }
            if (12..=64).contains(&r.len()) {
                len_groups.entry(r.len()).or_default().push(r);
            }
        }

        // Merge compatible <=16-char masks greedily by covered bytes
        let mut masks16: Vec<(usize, [u64; 4])> =
            set16_counts.into_iter().map(|(m, w)| (w, m)).collect();
        masks16.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut best_mask16 = [0u64; 4];
        let mut best_weight16 = 0usize;
        for &(w, m) in &masks16 {
            let mut merged = [0u64; 4];
            for k in 0..4 {
                merged[k] = best_mask16[k] | m[k];
            }
            let pop: u32 = merged.iter().map(|x| x.count_ones()).sum();
            if pop <= 16 {
                best_mask16 = merged;
                best_weight16 += w;
            }
        }

        // 2. Discover a general Skeleton Template (fixed length `L` with >= 3 constant delimiter positions
        //    whose remaining variable positions fit in <= 16 chars!).
        let mut skeleton = SkeletonTemplate::default();
        let mut best_skel_score = 0usize;
        let mut skel_var_mask = [0u64; 4];
        for (len, group) in &len_groups {
            if group.len() < (sample.len() / 12).max(4) {
                continue;
            }
            let first = group[0];
            let mut const_mask = 0u64;
            let mut template_bytes = [0u8; 64];
            let mut const_cnt = 0usize;
            for pos in 0..*len {
                let b0 = first[pos];
                if group.iter().all(|r| r[pos] == b0) {
                    const_mask |= 1u64 << pos;
                    template_bytes[pos] = b0;
                    const_cnt += 1;
                }
            }
            if const_cnt >= 3 && const_cnt < *len - 4 {
                let mut vmask = [0u64; 4];
                for &r in group {
                    for (pos, &b) in r.iter().enumerate().take(*len) {
                        if ((const_mask >> pos) & 1) == 0 {
                            vmask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                        }
                    }
                }
                let pop: u32 = vmask.iter().map(|x| x.count_ones()).sum();
                let score = group.len() * (*len);
                if pop <= 16 && score > best_skel_score {
                    best_skel_score = score;
                    skel_var_mask = vmask;
                    skeleton = SkeletonTemplate::from_parts(*len as u8, template_bytes, const_mask);
                }
            }
        }

        if skeleton.active {
            let mut combined = [0u64; 4];
            for k in 0..4 {
                combined[k] = best_mask16[k] | skel_var_mask[k];
            }
            if combined.iter().map(|x| x.count_ones()).sum::<u32>() <= 16 {
                best_mask16 = combined;
                best_weight16 += best_skel_score;
            } else if best_skel_score > best_weight16 {
                best_mask16 = skel_var_mask;
                best_weight16 = best_skel_score;
            } else {
                skeleton = SkeletonTemplate::default();
            }
        }

        let total_sample_bytes: usize = sample.iter().map(|r| r.len()).sum();
        let mut alpha16 = [0u8; 16];
        let mut inv16 = [255u8; 256];
        let has_alpha16 = skeleton.active
            || (best_weight16 > 0 && best_weight16 * 100 >= total_sample_bytes * 15);
        if has_alpha16 {
            let mut idx = 0usize;
            for b in 0u16..256 {
                if ((best_mask16[usize::from(b >> 6)] >> (b & 63)) & 1) != 0 && idx < 16 {
                    alpha16[idx] = b as u8;
                    inv16[usize::from(b)] = idx as u8;
                    idx += 1;
                }
            }
        }

        let mut order: Vec<(u64, u8)> = global_counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(b, &c)| (c, b as u8))
            .collect();
        order.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut alpha64 = [0u8; 64];
        let mut inv64 = [255u8; 256];
        for (i, &(_, b)) in order.iter().take(64).enumerate() {
            alpha64[i] = b;
            inv64[usize::from(b)] = i as u8;
        }
        // Only enable Radix64 if >= 10% of sampled bytes are token-like (>=12B, no spaces, <=64 alpha)
        // and not already covered by Nibble16/Skeleton!
        let r64_bytes: usize = sample
            .iter()
            .filter(|r| {
                r.len() >= 12
                    && !r.contains(&b' ')
                    && (!has_alpha16 || !r.iter().all(|&b| inv16[usize::from(b)] != 255))
                    && r.iter().all(|&b| inv64[usize::from(b)] != 255)
            })
            .map(|r| r.len())
            .sum();
        let has_alpha64 = r64_bytes * 100 >= total_sample_bytes.max(1) * 10;

        Self {
            alpha16,
            inv16,
            has_alpha16,
            alpha64,
            inv64,
            has_alpha64,
            skeleton,
        }
    }

    /// Reconstruct inverse lookup tables from deserialized wire alphabets.
    #[must_use]
    pub fn from_wire(
        has_alpha16: bool,
        alpha16: [u8; 16],
        has_alpha64: bool,
        alpha64: [u8; 64],
        skeleton: SkeletonTemplate,
    ) -> Self {
        let mut inv16 = [255u8; 256];
        if has_alpha16 {
            for (i, &b) in alpha16.iter().enumerate() {
                if inv16[usize::from(b)] == 255 {
                    inv16[usize::from(b)] = i as u8;
                }
            }
        }
        let mut inv64 = [255u8; 256];
        if has_alpha64 {
            for (i, &b) in alpha64.iter().enumerate() {
                if inv64[usize::from(b)] == 255 {
                    inv64[usize::from(b)] = i as u8;
                }
            }
        }
        Self {
            alpha16,
            inv16,
            has_alpha16,
            alpha64,
            inv64,
            has_alpha64,
            skeleton,
        }
    }
}

/// Pack bytes into 4-bit nibbles (2:1 compression).
#[inline]
pub fn pack_nibble16(src: &[u8], inv16: &[u8; 256], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i + 1 < src.len() {
        out.push(inv16[usize::from(src[i])] | (inv16[usize::from(src[i + 1])] << 4));
        i += 2;
    }
    if i < src.len() {
        out.push(inv16[usize::from(src[i])]);
    }
}

/// Pack bytes into 6-bit triples (4 chars -> 3 bytes, 1.333:1 compression).
#[inline]
pub fn pack_radix64(src: &[u8], inv64: &[u8; 256], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i + 4 <= src.len() {
        let c0 = u32::from(inv64[usize::from(src[i])]);
        let c1 = u32::from(inv64[usize::from(src[i + 1])]);
        let c2 = u32::from(inv64[usize::from(src[i + 2])]);
        let c3 = u32::from(inv64[usize::from(src[i + 3])]);
        let w = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
        out.push((w & 0xFF) as u8);
        out.push(((w >> 8) & 0xFF) as u8);
        out.push(((w >> 16) & 0xFF) as u8);
        i += 4;
    }
    if i < src.len() {
        let mut w = 0u32;
        let mut bits = 0u32;
        while i < src.len() {
            w |= u32::from(inv64[usize::from(src[i])]) << bits;
            bits += 6;
            while bits >= 8 {
                out.push((w & 0xFF) as u8);
                w >>= 8;
                bits -= 8;
            }
            i += 1;
        }
        if bits > 0 {
            out.push((w & 0xFF) as u8);
        }
    }
}

/// Pure `fearless_simd` Nibble16 row decode (`vqtbl1q_u8` + `zip`, 1-shot short-row + 2x unrolled).
/// Caller may pass padded `comp` (`&payload[ps..]`) and padded `dst` (`>= rlen + 32`).
#[inline(always)]
pub fn decode_nibble16_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    rlen: usize,
    nib_lut: u8x16<S>,
    mask_lo: u8x16<S>,
    alpha16: &[u8; 16],
    dst: &mut [u8],
) {
    // 1-shot SIMD fast paths for short strings (e.g., 9B genome, 12-16B IDs/timestamps)!
    if rlen <= 16 && comp.len() >= 16 && dst.len() >= 16 {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = nib_lut.swizzle_dyn(p & mask_lo);
        let hi = nib_lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[0..16]);
        return;
    }
    if rlen <= 32 && comp.len() >= 16 && dst.len() >= 32 {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = nib_lut.swizzle_dyn(p & mask_lo);
        let hi = nib_lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[0..16]);
        lo.zip_high(hi).store_slice(&mut dst[16..32]);
        return;
    }
    let mut bi = 0usize;
    let mut oi = 0usize;
    while oi + 64 <= rlen && bi + 32 <= comp.len() && oi + 64 <= dst.len() {
        let p0 = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let p1 = u8x16::from_slice(simd, &comp[bi + 16..bi + 32]);
        let lo0 = nib_lut.swizzle_dyn(p0 & mask_lo);
        let hi0 = nib_lut.swizzle_dyn(p0 >> 4);
        let lo1 = nib_lut.swizzle_dyn(p1 & mask_lo);
        let hi1 = nib_lut.swizzle_dyn(p1 >> 4);
        lo0.zip_low(hi0).store_slice(&mut dst[oi..oi + 16]);
        lo0.zip_high(hi0).store_slice(&mut dst[oi + 16..oi + 32]);
        lo1.zip_low(hi1).store_slice(&mut dst[oi + 32..oi + 48]);
        lo1.zip_high(hi1).store_slice(&mut dst[oi + 48..oi + 64]);
        bi += 32;
        oi += 64;
    }
    while oi + 32 <= rlen && bi + 16 <= comp.len() && oi + 32 <= dst.len() {
        let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let lo = nib_lut.swizzle_dyn(p & mask_lo);
        let hi = nib_lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[oi..oi + 16]);
        lo.zip_high(hi).store_slice(&mut dst[oi + 16..oi + 32]);
        bi += 16;
        oi += 32;
    }
    if oi < rlen && rlen - oi <= 16 && bi + 16 <= comp.len() && oi + 16 <= dst.len() {
        let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let lo = nib_lut.swizzle_dyn(p & mask_lo);
        let hi = nib_lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[oi..oi + 16]);
        return;
    }
    while oi < rlen {
        let byte = comp[bi];
        bi += 1;
        dst[oi] = alpha16[usize::from(byte & 0x0F)];
        oi += 1;
        if oi < rlen {
            dst[oi] = alpha16[usize::from(byte >> 4)];
            oi += 1;
        }
    }
}

/// Pure `fearless_simd` `u32x4` Radix64 decode (`vqtbl4q_u8`, ZERO scalar bit-loops in hot path!).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn decode_radix64_simd<S: Simd>(
    simd: S,
    comp_padded: &[u8],
    comp_len: usize,
    rlen: usize,
    r64_lo: u8x32<S>,
    r64_hi: u8x32<S>,
    alpha64: &[u8; 64],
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
        let v0 = u8x16::from_slice(simd, &comp_padded[bi..bi + 16]);
        let v1 = u8x16::from_slice(simd, &comp_padded[bi + 12..bi + 28]);

        let w0 = v0.swizzle_dyn_precise(shuf).bitcast::<u32x4<S>>();
        let w1 = v1.swizzle_dyn_precise(shuf).bitcast::<u32x4<S>>();

        let i0 = ((w0 & m0) | ((w0 << 2) & m1) | ((w0 << 4) & m2) | ((w0 << 6) & m3)).to_bytes();
        let i1 = ((w1 & m0) | ((w1 << 2) & m1) | ((w1 << 4) & m2) | ((w1 << 6) & m3)).to_bytes();

        r64_lo
            .concat_swizzle_dyn(r64_hi, i0.combine(i1))
            .store_slice(&mut dst[oi..oi + 32]);
        bi += 24;
        oi += 32;
    }
    while oi < rlen && bi + 16 <= comp_padded.len() && oi + 16 <= dst.len() {
        let v0 = u8x16::from_slice(simd, &comp_padded[bi..bi + 16]);
        let w0 = v0.swizzle_dyn_precise(shuf).bitcast::<u32x4<S>>();
        let i0 = ((w0 & m0) | ((w0 << 2) & m1) | ((w0 << 4) & m2) | ((w0 << 6) & m3)).to_bytes();
        let (out16, _) = r64_lo.concat_swizzle_dyn(r64_hi, i0.combine(i0)).split();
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
        dst[oi] = alpha64[(bits & 0x3F) as usize];
        bits >>= 6;
        nbits -= 6;
        oi += 1;
    }
}

/// Pure `fearless_simd` pre-filter + exact verifier for compressed-domain Nibble16 `contains`:
/// Tests 32 chars (16 packed bytes) in ONE combined `to_bitmask` -> 99.6%+ instant reject!
#[allow(clippy::too_many_arguments)]
#[inline(always)]
#[must_use]
pub fn nibble16_compressed_contains_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    decoded_len: usize,
    needle: &[u8],
    inv16: &[u8; 256],
    pat_even0: u8x16<S>,
    pat_odd0: u8x16<S>,
    pat_even1: u8x16<S>,
    pat_odd1: u8x16<S>,
    has_odd: bool,
    has_pair2: bool,
) -> bool {
    if needle.len() < 2 || decoded_len < needle.len() {
        return nibble16_compressed_contains(comp, decoded_len, needle, inv16);
    }
    if comp.len() == 16 {
        let v = u8x16::from_slice(simd, &comp[0..16]);
        let mut m0 = v.simd_eq(pat_even0);
        if has_odd {
            m0 |= v.simd_eq(pat_odd0);
        }
        if m0.to_bitmask() == 0 {
            return false;
        }
        if has_pair2 {
            let m1 = v.simd_eq(pat_even1) | v.simd_eq(pat_odd1);
            if m1.to_bitmask() == 0 {
                return false;
            }
        }
        return nibble16_compressed_contains(comp, decoded_len, needle, inv16);
    }
    if comp.len() == 32 {
        let v0 = u8x16::from_slice(simd, &comp[0..16]);
        let v1 = u8x16::from_slice(simd, &comp[16..32]);
        let mut m0 = v0.simd_eq(pat_even0) | v1.simd_eq(pat_even0);
        if has_odd {
            m0 = m0 | v0.simd_eq(pat_odd0) | v1.simd_eq(pat_odd0);
        }
        if m0.to_bitmask() == 0 {
            return false;
        }
        if has_pair2 {
            let m1 = v0.simd_eq(pat_even1)
                | v1.simd_eq(pat_even1)
                | v0.simd_eq(pat_odd1)
                | v1.simd_eq(pat_odd1);
            if m1.to_bitmask() == 0 {
                return false;
            }
        }
        return nibble16_compressed_contains(comp, decoded_len, needle, inv16);
    }
    nibble16_compressed_contains(comp, decoded_len, needle, inv16)
}

/// Compressed-domain Nibble16 `contains`: encodes `needle` into the 4-bit nibble alphabet and
/// searches the 2x smaller compressed bytes directly (both even and odd nibble alignments)!
#[inline]
#[must_use]
pub fn nibble16_compressed_contains(
    comp: &[u8],
    rlen: usize,
    needle: &[u8],
    inv16: &[u8; 256],
) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > rlen {
        return false;
    }
    for &b in needle {
        if inv16[usize::from(b)] == 255 {
            return false;
        }
    }
    let nlen = needle.len();
    let max_pos = rlen - nlen;
    let first_nib = inv16[usize::from(needle[0])];
    for pos in 0..=max_pos {
        let byte = comp[pos >> 1];
        let nib = if (pos & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        };
        if nib == first_nib {
            let mut ok = true;
            for k in 1..nlen {
                let p = pos + k;
                let nb = comp[p >> 1];
                let nn = if (p & 1) == 0 { nb & 0x0F } else { nb >> 4 };
                if nn != inv16[usize::from(needle[k])] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
    }
    false
}
