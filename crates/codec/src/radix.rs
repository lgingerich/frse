//! Pure `fearless_simd` Algebraic Radix Micro-Codecs & Skeleton-Template Engine.
//!
//! Zero platform intrinsics, zero `unsafe`:
//! - `Nibble16`: 4-bit alphabet unpack via `u8x16::swizzle_dyn` (`vqtbl1q_u8`, 2.0x ratio).
//! - `SkeletonNibble16`: general fixed-delimiter template (discovers UUIDs, ISO timestamps, MACs)
//!   + `Nibble16` (up to 2.25x ratio).
//! - `Radix64`: 6-bit alphabet unpack via `u32x4` bit-scatter + `u8x32::concat_swizzle_dyn`
//!   (`vqtbl4q_u8`, 1.33x ratio).

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use fearless_simd::{Simd, prelude::*, u8x16, u8x32, u32x4};

use crate::config::CodecError;
use crate::sym::coprime_stride;
use crate::wire::WireReader;

/// Preloaded `fearless_simd` LUT registers shared across hot batch decode & filter loops.
#[derive(Clone, Copy)]
pub(crate) struct RadixSimdRegs<S: Simd> {
    pub(crate) nib_lut: u8x16<S>,
    pub(crate) mask_lo: u8x16<S>,
    pub(crate) r64_lo: u8x32<S>,
    pub(crate) r64_hi: u8x32<S>,
}

impl<S: Simd> RadixSimdRegs<S> {
    #[inline(always)]
    pub(crate) fn load(simd: S, radix: &RadixModel) -> Self {
        Self {
            nib_lut: u8x16::from_slice(simd, &radix.alpha16),
            mask_lo: u8x16::splat(simd, 0x0F),
            r64_lo: u8x32::from_slice(simd, &radix.alpha64[0..32]),
            r64_hi: u8x32::from_slice(simd, &radix.alpha64[32..64]),
        }
    }
}

/// Preloaded `SkeletonNibble16` scatter registers for <=48B templates with <=32 variable bytes.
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
            fast: skel.active && skel.var_len <= 32 && skel.total_len <= 48,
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

/// Precomputed SIMD patterns for compressed-domain `Nibble16` substring pre-filtering.
#[derive(Clone, Copy)]
pub(crate) struct NibbleNeedleSimd<S: Simd> {
    pub(crate) pat_even0: u8x16<S>,
    pub(crate) pat_odd0: u8x16<S>,
    pub(crate) pat_even1: u8x16<S>,
    pub(crate) pat_odd1: u8x16<S>,
    pub(crate) has_odd: bool,
    pub(crate) has_pair2: bool,
}

impl<S: Simd> NibbleNeedleSimd<S> {
    #[inline(always)]
    pub(crate) fn prepare(simd: S, needle: &[u8], inv16: &[u8; 256], possible: bool) -> Self {
        let pack_pair = |a: u8, b: u8| inv16[usize::from(a)] | (inv16[usize::from(b)] << 4);
        let pat_even0 = if possible && needle.len() >= 2 {
            pack_pair(needle[0], needle[1])
        } else {
            0
        };
        let has_odd = possible && needle.len() >= 3;
        let pat_odd0 = if has_odd {
            pack_pair(needle[1], needle[2])
        } else {
            0
        };
        let has_pair2 = possible && needle.len() >= 5;
        let pat_even1 = if has_pair2 {
            pack_pair(needle[2], needle[3])
        } else {
            0
        };
        let pat_odd1 = if has_pair2 {
            pack_pair(needle[3], needle[4])
        } else {
            0
        };
        Self {
            pat_even0: u8x16::splat(simd, pat_even0),
            pat_odd0: u8x16::splat(simd, pat_odd0),
            pat_even1: u8x16::splat(simd, pat_even1),
            pat_odd1: u8x16::splat(simd, pat_odd1),
            has_odd,
            has_pair2,
        }
    }
}

/// Fixed-length skeleton template: constant delimiter bytes at fixed positions plus variable
/// payload positions packed via `Nibble16` (4 bits/char).
#[derive(Debug, Clone)]
pub(crate) struct SkeletonTemplate {
    pub(crate) active: bool,
    pub(crate) total_len: u8,
    pub(crate) template_bytes: [u8; 64],
    pub(crate) const_mask: u64,
    pub(crate) var_len: u8,
    pub(crate) var_positions: [u8; 64],
    pub(crate) out_src_idx: [[u8; 16]; 4],
    pub(crate) out_const_vals: [[u8; 16]; 4],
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
            out_const_vals: [[0u8; 16]; 4],
        }
    }
}

impl SkeletonTemplate {
    /// Build precomputed SIMD scatter tables from `(total_len, template_bytes, const_mask)`.
    #[must_use]
    pub(crate) fn from_parts(total_len: u8, template_bytes: [u8; 64], const_mask: u64) -> Self {
        if total_len == 0 || total_len > 64 {
            return Self::default();
        }
        let mut var_positions = [0u8; 64];
        let mut var_len = 0usize;
        let mut out_src_idx = [[64u8; 16]; 4];
        let mut out_const_vals = [[0u8; 16]; 4];

        for (i, &tb) in template_bytes
            .iter()
            .enumerate()
            .take(usize::from(total_len))
        {
            let chunk = i / 16;
            let lane = i % 16;
            if ((const_mask >> i) & 1) != 0 {
                out_src_idx[chunk][lane] = 64; // out-of-range -> zero in precise swizzle
                out_const_vals[chunk][lane] = tb;
            } else {
                out_src_idx[chunk][lane] = var_len as u8;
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
            out_const_vals,
        }
    }

    /// Deserialize and validate a skeleton template from the wire stream.
    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        let total_len = reader.read_u8()?;
        if total_len == 0 || total_len > 64 {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton template total_len out of 1..=64 range",
            });
        }
        let const_mask = reader.read_u64_le()?;
        if total_len < 64 && (const_mask >> u32::from(total_len)) != 0 {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton const_mask sets bits past total_len",
            });
        }
        let mut template_bytes = [0u8; 64];
        let mut m = const_mask;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            template_bytes[p] = reader.read_u8()?;
            m &= m - 1;
        }
        Ok(Self::from_parts(total_len, template_bytes, const_mask))
    }

    /// Check if `row` matches this skeleton's constant bytes and all variable positions are in `inv16`.
    #[inline]
    #[must_use]
    pub(crate) fn matches(&self, row: &[u8], inv16: &[u8; 256]) -> bool {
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
        self.var_positions[..usize::from(self.var_len)]
            .iter()
            .all(|&vp| inv16[usize::from(row[usize::from(vp)])] != 255)
    }

    /// Check whether `b` appears as one of this skeleton's constant delimiter bytes.
    #[inline]
    #[must_use]
    pub(crate) fn has_const_byte(&self, b: u8) -> bool {
        let mut m = self.const_mask;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            if self.template_bytes[p] == b {
                return true;
            }
            m &= m - 1;
        }
        false
    }

    /// Pack variable bytes of `row` into 4-bit nibbles.
    #[inline]
    pub(crate) fn encode(&self, row: &[u8], inv16: &[u8; 256], out: &mut Vec<u8>) {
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

    /// Preloaded-register SIMD decode for `var_len <= 32` and `total_len <= 48` (e.g. 36B UUIDs).
    #[inline(always)]
    pub(crate) fn decode_32var_simd<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        regs: RadixSimdRegs<S>,
        skel_regs: SkeletonSimdRegs<S>,
        dst: &mut [u8],
    ) {
        let p = u8x16::from_slice(simd, &comp[0..16]);
        let lo = regs.nib_lut.swizzle_dyn(p & regs.mask_lo);
        let hi = regs.nib_lut.swizzle_dyn(p >> 4);
        let v0 = lo.zip_low(hi);
        let v1 = lo.zip_high(hi);
        let req = skel_regs.chunks * 16;
        if dst.len() >= req {
            scatter_32var_chunks(v0, v1, skel_regs, dst);
        } else {
            let mut tmp = [0u8; 64];
            scatter_32var_chunks(v0, v1, skel_regs, &mut tmp);
            let tlen = usize::from(self.total_len);
            dst[..tlen].copy_from_slice(&tmp[..tlen]);
        }
    }

    /// General pure `fearless_simd` decode of a skeleton-nibble row (`total_len <= 64`).
    #[inline(always)]
    pub(crate) fn decode_simd<S: Simd>(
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
                self.scatter_v32(simd, v0, v1, n_chunks, dst);
            } else {
                let mut tmp = [0u8; 64];
                self.scatter_v32(simd, v0, v1, n_chunks, &mut tmp);
                dst[..tlen].copy_from_slice(&tmp[..tlen]);
            }
            return;
        }

        // General path for arbitrary `vl <= 64` (or `comp.len() < 16`).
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
            self.scatter_v64(simd, v_lo, v_hi, n_chunks, dst);
        } else {
            let mut tmp = [0u8; 64];
            self.scatter_v64(simd, v_lo, v_hi, n_chunks, &mut tmp);
            dst[..tlen].copy_from_slice(&tmp[..tlen]);
        }
    }

    #[inline(always)]
    fn scatter_v32<S: Simd>(
        &self,
        simd: S,
        v0: u8x16<S>,
        v1: u8x16<S>,
        n_chunks: usize,
        out: &mut [u8],
    ) {
        for c in 0..n_chunks {
            let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
            let scattered = v0.concat_swizzle_dyn_precise(v1, idx);
            let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
            (scattered | cvals).store_slice(&mut out[c * 16..c * 16 + 16]);
        }
    }

    #[inline(always)]
    fn scatter_v64<S: Simd>(
        &self,
        simd: S,
        v_lo: u8x32<S>,
        v_hi: u8x32<S>,
        n_chunks: usize,
        out: &mut [u8],
    ) {
        for c in 0..n_chunks {
            let idx = u8x16::from_slice(simd, &self.out_src_idx[c]);
            let (scattered, _) = v_lo
                .concat_swizzle_dyn_precise(v_hi, idx.combine(idx))
                .split();
            let cvals = u8x16::from_slice(simd, &self.out_const_vals[c]);
            (scattered | cvals).store_slice(&mut out[c * 16..c * 16 + 16]);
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

/// Discovered block-level algebraic radix metadata (alphabets + optional skeleton template).
#[derive(Debug, Clone)]
pub(crate) struct RadixModel {
    pub(crate) alpha16: [u8; 16],
    pub(crate) inv16: [u8; 256],
    pub(crate) has_alpha16: bool,
    pub(crate) alpha64: [u8; 64],
    pub(crate) inv64: [u8; 256],
    pub(crate) has_alpha64: bool,
    pub(crate) skeleton: SkeletonTemplate,
}

impl RadixModel {
    /// Empty disabled model (for ablation or non-radix blocks).
    #[must_use]
    pub(crate) fn disabled() -> Self {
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

    /// Number of usable `Nibble16` digits: the leading run of pairwise-distinct `alpha16` entries.
    /// Higher digits only decode to a byte an earlier digit already encodes (zero padding), so
    /// canonical payloads never contain them.
    #[must_use]
    pub(crate) fn alpha16_digits(&self) -> usize {
        distinct_prefix_len(&self.alpha16)
    }

    /// Number of usable `Radix64` digits (see [`Self::alpha16_digits`]).
    #[must_use]
    pub(crate) fn alpha64_digits(&self) -> usize {
        distinct_prefix_len(&self.alpha64)
    }

    /// True if any algebraic radix representation is active.
    #[inline]
    #[must_use]
    pub(crate) const fn is_any_active(&self) -> bool {
        self.skeleton.active || self.has_alpha16 || self.has_alpha64
    }

    /// Discover row-consistent 16-char alphabet, 64-char alphabet, and fixed-delimiter skeleton
    /// template from a strided sample (handles mixed-regime blocks cleanly).
    #[must_use]
    pub(crate) fn discover(rows: &[&[u8]]) -> Self {
        if rows.is_empty() {
            return Self::disabled();
        }
        let step = coprime_stride((rows.len() / 512).max(1));
        let sample: Vec<&[u8]> = (0..rows.len())
            .step_by(step)
            .map(|idx| rows[idx])
            .filter(|r| !r.is_empty())
            .collect();
        if sample.is_empty() {
            return Self::disabled();
        }

        let mut set16_counts: HashMap<[u64; 4], usize> = HashMap::with_capacity(64);
        let mut global_counts = [0u64; 256];
        // Ordered by length so ties in `discover_skeleton` resolve identically on every run.
        let mut len_groups: BTreeMap<usize, Vec<&[u8]>> = BTreeMap::new();

        for &r in &sample {
            let mut mask = [0u64; 4];
            for &b in r {
                global_counts[usize::from(b)] += 1;
                mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
            if r.len() >= 8 && mask_popcount(mask) <= 16 {
                *set16_counts.entry(mask).or_insert(0) += r.len();
            }
            if (12..=64).contains(&r.len()) {
                len_groups.entry(r.len()).or_default().push(r);
            }
        }

        let (mut best_mask16, mut best_weight16) = merge_compatible_alpha16(set16_counts);
        let (mut skeleton, skel_var_mask, best_skel_score) =
            discover_skeleton(&len_groups, sample.len());

        if skeleton.active {
            let combined = mask_or(best_mask16, skel_var_mask);
            if mask_popcount(combined) <= 16 {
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
        let has_alpha16 = skeleton.active
            || (best_weight16 > 0 && best_weight16 * 100 >= total_sample_bytes * 15);
        let (alpha16, inv16) = build_alpha16(best_mask16, has_alpha16);
        let (has_alpha64, alpha64, inv64) = discover_alpha64(
            &global_counts,
            &sample,
            total_sample_bytes,
            has_alpha16,
            &inv16,
        );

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
    pub(crate) fn from_wire(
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

#[inline]
fn mask_popcount(mask: [u64; 4]) -> u32 {
    mask.iter().map(|m| m.count_ones()).sum()
}

#[inline]
fn mask_or(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
}

fn merge_compatible_alpha16(set16_counts: HashMap<[u64; 4], usize>) -> ([u64; 4], usize) {
    let mut masks16: Vec<(usize, [u64; 4])> =
        set16_counts.into_iter().map(|(m, w)| (w, m)).collect();
    // Break weight ties by mask so the merge order never depends on `HashMap` iteration order.
    masks16.sort_unstable_by_key(|&(w, m)| (Reverse(w), m));
    let mut best_mask = [0u64; 4];
    let mut best_weight = 0usize;
    for &(w, m) in &masks16 {
        let merged = mask_or(best_mask, m);
        if mask_popcount(merged) <= 16 {
            best_mask = merged;
            best_weight += w;
        }
    }
    (best_mask, best_weight)
}

fn discover_skeleton(
    len_groups: &BTreeMap<usize, Vec<&[u8]>>,
    sample_len: usize,
) -> (SkeletonTemplate, [u64; 4], usize) {
    let min_group = (sample_len / 12).max(4);
    let mut skeleton = SkeletonTemplate::default();
    let mut best_score = 0usize;
    let mut best_var_mask = [0u64; 4];

    for (&len, group) in len_groups {
        if group.len() < min_group {
            continue;
        }
        let first = group[0];
        let mut const_mask = 0u64;
        let mut template_bytes = [0u8; 64];
        let mut const_cnt = 0usize;
        for pos in 0..len {
            let b0 = first[pos];
            if group.iter().all(|r| r[pos] == b0) {
                const_mask |= 1u64 << pos;
                template_bytes[pos] = b0;
                const_cnt += 1;
            }
        }
        if const_cnt < 3 || const_cnt >= len - 4 {
            continue;
        }
        let mut vmask = [0u64; 4];
        for &r in group {
            for (pos, &b) in r.iter().enumerate().take(len) {
                if ((const_mask >> pos) & 1) == 0 {
                    vmask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
            }
        }
        let score = group.len() * len;
        if mask_popcount(vmask) <= 16 && score > best_score {
            best_score = score;
            best_var_mask = vmask;
            skeleton = SkeletonTemplate::from_parts(len as u8, template_bytes, const_mask);
        }
    }
    (skeleton, best_var_mask, best_score)
}

fn build_alpha16(mask: [u64; 4], active: bool) -> ([u8; 16], [u8; 256]) {
    let mut alpha16 = [0u8; 16];
    let mut inv16 = [255u8; 256];
    if !active {
        return (alpha16, inv16);
    }
    let mut idx = 0usize;
    for b in 0u16..256 {
        if ((mask[usize::from(b >> 6)] >> (b & 63)) & 1) != 0 && idx < 16 {
            alpha16[idx] = b as u8;
            inv16[usize::from(b)] = idx as u8;
            idx += 1;
        }
    }
    (alpha16, inv16)
}

fn discover_alpha64(
    global_counts: &[u64; 256],
    sample: &[&[u8]],
    total_sample_bytes: usize,
    has_alpha16: bool,
    inv16: &[u8; 256],
) -> (bool, [u8; 64], [u8; 256]) {
    let mut order: Vec<(u64, u8)> = global_counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(b, &c)| (c, b as u8))
        .collect();
    order.sort_unstable_by_key(|a| Reverse(a.0));
    let mut alpha64 = [0u8; 64];
    let mut inv64 = [255u8; 256];
    for (i, &(_, b)) in order.iter().take(64).enumerate() {
        alpha64[i] = b;
        inv64[usize::from(b)] = i as u8;
    }
    // Only enable Radix64 if >= 10% of sampled bytes are token-like (>=12B, no spaces, <=64 alpha)
    // and not already covered by Nibble16/Skeleton.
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
    (has_alpha64, alpha64, inv64)
}

fn distinct_prefix_len(alpha: &[u8]) -> usize {
    let mut seen = [false; 256];
    alpha
        .iter()
        .take_while(|&&b| !std::mem::replace(&mut seen[usize::from(b)], true))
        .count()
}

/// True iff `comp` (exactly `n.div_ceil(2)` bytes) holds `n` 4-bit digits all `< digits`, with
/// a zero padding nibble when `n` is odd — the exact form [`pack_nibble16`] emits.
#[must_use]
pub(crate) fn nibbles_canonical(comp: &[u8], n: usize, digits: usize) -> bool {
    if n % 2 == 1 && comp.get(n / 2).is_some_and(|&b| b >> 4 != 0) {
        return false;
    }
    digits >= 16 || (0..n).all(|i| usize::from((comp[i >> 1] >> ((i & 1) * 4)) & 0x0F) < digits)
}

/// True iff `comp` (exactly `(6 * n).div_ceil(8)` bytes) holds `n` 6-bit digits all `< digits`,
/// with zero padding bits after the last digit — the exact form [`pack_radix64`] emits.
#[must_use]
pub(crate) fn radix64_canonical(comp: &[u8], n: usize, digits: usize) -> bool {
    let tail_bits = (n * 6) % 8;
    if tail_bits != 0 && comp.last().is_some_and(|&b| b >> tail_bits != 0) {
        return false;
    }
    digits >= 64
        || (0..n).all(|i| {
            let bit = i * 6;
            let lo = u16::from(comp[bit >> 3]);
            let hi = u16::from(comp.get((bit >> 3) + 1).copied().unwrap_or(0));
            usize::from(((lo | (hi << 8)) >> (bit & 7)) & 0x3F) < digits
        })
}

/// Pack bytes into 4-bit nibbles (2:1 compression).
#[inline]
pub(crate) fn pack_nibble16(src: &[u8], inv16: &[u8; 256], out: &mut Vec<u8>) {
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
pub(crate) fn pack_radix64(src: &[u8], inv64: &[u8; 256], out: &mut Vec<u8>) {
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
pub(crate) fn decode_nibble16_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    rlen: usize,
    nib_lut: u8x16<S>,
    mask_lo: u8x16<S>,
    alpha16: &[u8; 16],
    dst: &mut [u8],
) {
    // 1-shot SIMD fast paths for short strings (e.g., 9B genome, 12-32B IDs/timestamps).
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

/// Pure `fearless_simd` `u32x4` Radix64 decode (`vqtbl4q_u8`, zero scalar bit-loops in hot path).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn decode_radix64_simd<S: Simd>(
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
/// tests 32 chars (16 packed bytes) in one combined `to_bitmask` for >99.6% instant reject.
#[inline(always)]
#[must_use]
pub(crate) fn nibble16_compressed_contains_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    decoded_len: usize,
    needle: &[u8],
    inv16: &[u8; 256],
    pat: NibbleNeedleSimd<S>,
) -> bool {
    // A 2-char needle at an odd nibble offset straddles two packed bytes, so no single-byte
    // pattern can pre-filter it; only `len >= 3` guarantees a whole packed pair at either parity.
    if needle.len() < 3 || decoded_len < needle.len() {
        return nibble16_compressed_contains(comp, decoded_len, needle, inv16);
    }
    if comp.len() == 16 {
        let v = u8x16::from_slice(simd, &comp[0..16]);
        let mut m0 = v.simd_eq(pat.pat_even0);
        if pat.has_odd {
            m0 |= v.simd_eq(pat.pat_odd0);
        }
        if m0.to_bitmask() == 0 {
            return false;
        }
        if pat.has_pair2 {
            let m1 = v.simd_eq(pat.pat_even1) | v.simd_eq(pat.pat_odd1);
            if m1.to_bitmask() == 0 {
                return false;
            }
        }
        return nibble16_compressed_contains(comp, decoded_len, needle, inv16);
    }
    if comp.len() == 32 {
        let v0 = u8x16::from_slice(simd, &comp[0..16]);
        let v1 = u8x16::from_slice(simd, &comp[16..32]);
        let mut m0 = v0.simd_eq(pat.pat_even0) | v1.simd_eq(pat.pat_even0);
        if pat.has_odd {
            m0 = m0 | v0.simd_eq(pat.pat_odd0) | v1.simd_eq(pat.pat_odd0);
        }
        if m0.to_bitmask() == 0 {
            return false;
        }
        if pat.has_pair2 {
            let m1 = v0.simd_eq(pat.pat_even1)
                | v1.simd_eq(pat.pat_even1)
                | v0.simd_eq(pat.pat_odd1)
                | v1.simd_eq(pat.pat_odd1);
            if m1.to_bitmask() == 0 {
                return false;
            }
        }
        return nibble16_compressed_contains(comp, decoded_len, needle, inv16);
    }
    nibble16_compressed_contains(comp, decoded_len, needle, inv16)
}

/// Compressed-domain Nibble16 `contains`: encodes `needle` into the 4-bit nibble alphabet and
/// searches the 2x smaller compressed bytes directly across both even and odd nibble alignments.
#[inline]
#[must_use]
pub(crate) fn nibble16_compressed_contains(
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
            for (k, &nb_target) in needle.iter().enumerate().skip(1) {
                let p = pos + k;
                let nb = comp[p >> 1];
                let nn = if (p & 1) == 0 { nb & 0x0F } else { nb >> 4 };
                if nn != inv16[usize::from(nb_target)] {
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

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;

    #[test]
    fn nibble16_and_radix64_roundtrip_all_lengths() {
        let hex: Vec<&[u8]> = vec![
            b"0123456789abcdef0123456789abcdef",
            b"fedcba9876543210fedcba9876543210",
            b"deadbeefcafebabe0123456789abcdef",
            b"00112233445566778899aabbccddeeff",
        ];
        let model = RadixModel::discover(&hex);
        assert!(model.has_alpha16);

        let full =
            b"0123456789abcdefdeadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff";
        for len in 1..=full.len() {
            let src = &full[..len];
            let mut packed = Vec::new();
            pack_nibble16(src, &model.inv16, &mut packed);
            packed.resize(packed.len() + 32, 0);
            let mut dst = vec![0u8; len + 64];
            dispatch!(Level::new(), simd => {
                let regs = RadixSimdRegs::load(simd, &model);
                decode_nibble16_simd(simd, &packed, len, regs.nib_lut, regs.mask_lo, &model.alpha16, &mut dst);
            });
            assert_eq!(&dst[..len], src, "nibble16 mismatch at len={len}");
        }

        let b64_rows: Vec<&[u8]> = vec![
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            b"0123456789+/ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
            b"zyxwvutsrqponmlkjihgfedcbaZYXWVUTSRQPONMLKJIHGFEDCBA9876543210/+",
            b"aB3dE6gH9jK2mN5pQ8sT1vW4yZ7+0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        ];
        let model64 = RadixModel::discover(&b64_rows);
        assert!(model64.has_alpha64);

        let src64 = b64_rows[0];
        for len in 1..=src64.len() {
            let src = &src64[..len];
            let mut packed = Vec::new();
            pack_radix64(src, &model64.inv64, &mut packed);
            let comp_len = packed.len();
            packed.resize(comp_len + 32, 0);
            let mut dst = vec![0u8; len + 64];
            dispatch!(Level::new(), simd => {
                let regs = RadixSimdRegs::load(simd, &model64);
                decode_radix64_simd(
                    simd,
                    &packed,
                    comp_len,
                    len,
                    regs.r64_lo,
                    regs.r64_hi,
                    &model64.alpha64,
                    &mut dst,
                );
            });
            assert_eq!(&dst[..len], src, "radix64 mismatch at len={len}");
        }
    }

    #[test]
    fn skeleton_wire_rejects_invalid_mask() {
        // total_len = 8, but const_mask sets bit 10 (>= total_len).
        let mut wire = vec![8u8];
        wire.extend_from_slice(&(1u64 << 10).to_le_bytes());
        wire.push(b'-');
        let mut r = WireReader::new(&wire);
        assert!(matches!(
            SkeletonTemplate::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
