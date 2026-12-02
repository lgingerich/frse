//! Pure `fearless_simd` Algebraic Radix micro-codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`)
//! with optional PFOR-style sparse exception patching ([`RadixExceptions`]).
//!
//! Information-theoretic bounded-alphabet SIMD layer (zero platform intrinsics, zero `unsafe`):
//! - [`Alpha16`] (`Nibble16`, `|Σ| <= 16`): 4-bit alphabet unpack via `u8x16::swizzle_dyn` (`2.0x`).
//! - [`SkeletonTemplate`] (`SkeletonNibble16`): fixed-length constant-delimiter mask + 4-bit
//!   variable alphabet (UUIDs, ISO-8601 timestamps, MAC addresses, structured IDs).
//! - [`Alpha64`] (`Radix64`, `|Σ| <= 64`): 6-bit alphabet unpack via `u32x4` bit-scatter +
//!   `u8x32::concat_swizzle_dyn` (`1.33x`, exact Shannon bound for Base64/Base62/ULID/JWT tokens).
//! - [`RadixExceptions`]: PFOR-style sparse patch table isolating dirty/sentinel rows (e.g.
//!   `"N/A"`, `"null"`, `""`) without disqualifying the block from uniform SIMD radix decoding.

use fearless_simd::{Simd, prelude::*, u8x16, u8x32, u32x4};

use crate::bytes::coprime_stride;
use crate::config::CodecError;
use crate::wire::{
    CountingSink, WireReader, WireSink, read_compact_u32_lens, read_compact_u32_slice,
    write_compact_u32_lens, write_compact_u32_slice,
};

/// Bounded `N`-byte alphabet (`16` for 4-bit nibbles, `64` for 6-bit radix) with inverse LUT
/// (`255` = absent).
#[derive(Debug, Clone)]
pub(crate) struct Alphabet<const N: usize> {
    pub(crate) alpha: [u8; N],
    pub(crate) inv: [u8; 256],
}

pub(crate) type Alpha16 = Alphabet<16>;
pub(crate) type Alpha64 = Alphabet<64>;

impl<const N: usize> Alphabet<N> {
    #[must_use]
    pub(crate) fn from_alpha(alpha: [u8; N]) -> Self {
        let mut inv = [255u8; 256];
        for (i, &b) in alpha.iter().enumerate() {
            if inv[usize::from(b)] == 255 {
                inv[usize::from(b)] = i as u8;
            }
        }
        Self { alpha, inv }
    }

    #[must_use]
    pub(crate) fn from_mask(mask: [u64; 4]) -> Self {
        let mut alpha = [0u8; N];
        let mut inv = [255u8; 256];
        let mut idx = 0usize;
        for b in 0u16..256 {
            if ((mask[usize::from(b >> 6)] >> (b & 63)) & 1) != 0 && idx < N {
                alpha[idx] = b as u8;
                inv[usize::from(b)] = idx as u8;
                idx += 1;
            }
        }
        Self { alpha, inv }
    }

    /// True iff every byte in `slice` belongs to this alphabet.
    #[inline]
    #[must_use]
    pub(crate) fn covers(&self, slice: &[u8]) -> bool {
        slice.iter().all(|&b| self.inv[usize::from(b)] != 255)
    }

    /// Leading run of pairwise-distinct entries in `alpha` (number of canonical digits).
    #[must_use]
    pub(crate) fn digits(&self) -> usize {
        let mut seen = [false; 256];
        self.alpha
            .iter()
            .take_while(|&&b| !std::mem::replace(&mut seen[usize::from(b)], true))
            .count()
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.extend_bytes(&self.alpha);
    }

    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        Ok(Self::from_alpha(reader.read_array::<N>()?))
    }
}

impl Alpha16 {
    /// Pack bytes into 4-bit nibbles (2 chars -> 1 byte, 2.0x compression).
    #[inline]
    pub(crate) fn encode(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut i = 0usize;
        while i + 1 < src.len() {
            out.push(self.inv[usize::from(src[i])] | (self.inv[usize::from(src[i + 1])] << 4));
            i += 2;
        }
        if i < src.len() {
            out.push(self.inv[usize::from(src[i])]);
        }
    }

    /// True iff `comp` (`n.div_ceil(2)` bytes) holds `n` canonical 4-bit digits `< digits`.
    #[must_use]
    pub(crate) fn is_canonical(&self, comp: &[u8], n: usize, digits: usize) -> bool {
        if n % 2 == 1 && comp.get(n / 2).is_some_and(|&b| b >> 4 != 0) {
            return false;
        }
        digits >= 16 || (0..n).all(|i| usize::from((comp[i >> 1] >> ((i & 1) * 4)) & 0x0F) < digits)
    }
}

impl Alpha64 {
    /// Pack bytes into 6-bit triples (4 chars -> 3 bytes, 1.333x compression).
    #[inline]
    pub(crate) fn encode(&self, src: &[u8], out: &mut Vec<u8>) {
        let (chunks, rem) = src.as_chunks::<4>();
        for ch in chunks {
            let w = u32::from(self.inv[usize::from(ch[0])])
                | (u32::from(self.inv[usize::from(ch[1])]) << 6)
                | (u32::from(self.inv[usize::from(ch[2])]) << 12)
                | (u32::from(self.inv[usize::from(ch[3])]) << 18);
            out.push((w & 0xFF) as u8);
            out.push(((w >> 8) & 0xFF) as u8);
            out.push(((w >> 16) & 0xFF) as u8);
        }
        if !rem.is_empty() {
            let mut w = 0u32;
            let mut bits = 0u32;
            for &b in rem {
                w |= u32::from(self.inv[usize::from(b)]) << bits;
                bits += 6;
                while bits >= 8 {
                    out.push((w & 0xFF) as u8);
                    w >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push((w & 0xFF) as u8);
            }
        }
    }

    /// True iff `comp` (`(n * 6).div_ceil(8)` bytes) holds `n` canonical 6-bit digits `< digits`
    /// with zero trailing padding bits.
    #[must_use]
    pub(crate) fn is_canonical(&self, comp: &[u8], n: usize, digits: usize) -> bool {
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
}

/// PFOR-style sparse exception table for block-uniform radix codecs (`SkeletonNibble16`,
/// `Nibble16`, `Radix64`).
///
/// Only allocated and serialized when at least one row violates the block's radix alphabet or
/// skeleton (`HeaderFlags::has_exceptions == true`); clean blocks store `None` at zero overhead.
#[derive(Debug, Clone)]
pub(crate) struct RadixExceptions {
    /// Strictly ascending row IDs (`1 <= row_ids.len() <= num_rows`).
    pub(crate) row_ids: Vec<u32>,
    /// Prefix-sum byte offsets into `data` (`row_ids.len() + 1`).
    pub(crate) offsets: Vec<u32>,
    /// Concatenated raw residual bytes for each exception row.
    pub(crate) data: Vec<u8>,
}

impl RadixExceptions {
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.row_ids.len()
    }

    #[inline]
    #[must_use]
    pub(crate) fn len_of(&self, ex_idx: usize) -> usize {
        (self.offsets[ex_idx + 1] - self.offsets[ex_idx]) as usize
    }

    #[inline]
    #[must_use]
    pub(crate) fn get(&self, row_id: usize) -> Option<&[u8]> {
        let idx = self.row_ids.binary_search(&(row_id as u32)).ok()?;
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        Some(&self.data[s..e])
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &[u8])> + '_ {
        self.row_ids.iter().enumerate().map(|(i, &r)| {
            let s = self.offsets[i] as usize;
            let e = self.offsets[i + 1] as usize;
            (r as usize, &self.data[s..e])
        })
    }

    #[must_use]
    pub(crate) fn wire_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.0
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.write_u32_le(self.row_ids.len() as u32);
        write_compact_u32_slice(&self.row_ids, out);
        write_compact_u32_lens(&self.offsets, out);
        out.extend_bytes(&self.data);
    }

    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        num_rows: usize,
    ) -> Result<Self, CodecError> {
        let n = reader.read_u32_le()? as usize;
        if n == 0 || n > num_rows {
            return Err(CodecError::CorruptBlock {
                detail: "radix exception count must be in 1..=num_rows",
            });
        }
        let row_ids = read_compact_u32_slice(reader, n)?;
        for i in 0..n {
            if (row_ids[i] as usize) >= num_rows || (i > 0 && row_ids[i] <= row_ids[i - 1]) {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception row_ids must be strictly ascending and in bounds",
                });
            }
        }
        let offsets = read_compact_u32_lens(reader, n)?;
        let total = offsets[n] as usize;
        let data = reader.read_bytes(total)?.to_vec();
        Ok(Self {
            row_ids,
            offsets,
            data,
        })
    }
}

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

/// Precomputed SIMD byte-pair patterns for compressed-domain `Nibble16` substring pre-filtering.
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
    pub(crate) fn prepare(simd: S, needle: &[u8], alpha: &Alpha16, possible: bool) -> Self {
        let pack_pair = |a: u8, b: u8| alpha.inv[usize::from(a)] | (alpha.inv[usize::from(b)] << 4);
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
/// payload positions packed via [`Alpha16`] (4 bits/char).
#[derive(Debug, Clone)]
pub(crate) struct SkeletonTemplate {
    pub(crate) total_len: u8,
    pub(crate) template_bytes: [u8; 64],
    pub(crate) const_mask: u64,
    pub(crate) var_len: u8,
    pub(crate) var_positions: [u8; 64],
    pub(crate) out_src_idx: [[u8; 16]; 4],
    pub(crate) out_const_vals: [[u8; 16]; 4],
}

impl SkeletonTemplate {
    /// Build precomputed SIMD scatter tables from `(total_len, template_bytes, const_mask)`.
    #[must_use]
    pub(crate) fn from_parts(total_len: u8, template_bytes: [u8; 64], const_mask: u64) -> Self {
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
                out_src_idx[chunk][lane] = 64;
                out_const_vals[chunk][lane] = tb;
            } else {
                out_src_idx[chunk][lane] = var_len as u8;
                out_const_vals[chunk][lane] = 0;
                var_positions[var_len] = i as u8;
                var_len += 1;
            }
        }

        Self {
            total_len,
            template_bytes,
            const_mask,
            var_len: var_len as u8,
            var_positions,
            out_src_idx,
            out_const_vals,
        }
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.push_byte(self.total_len);
        out.write_u64_le(self.const_mask);
        let mut m = self.const_mask;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            out.push_byte(self.template_bytes[p]);
            m &= m - 1;
        }
    }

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

    /// True iff `b` appears as one of this skeleton's constant delimiter bytes.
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

    /// True iff `row` matches this skeleton's exact length, constant delimiters, and variable
    /// 4-bit alphabet `alpha`.
    #[inline]
    #[must_use]
    pub(crate) fn matches_row(&self, row: &[u8], alpha: &Alpha16) -> bool {
        if row.len() != usize::from(self.total_len) {
            return false;
        }
        let mut m = self.const_mask;
        while m != 0 {
            let pos = m.trailing_zeros() as usize;
            if row[pos] != self.template_bytes[pos] {
                return false;
            }
            m &= m - 1;
        }
        self.var_positions[..usize::from(self.var_len)]
            .iter()
            .all(|&vp| alpha.inv[usize::from(row[usize::from(vp)])] != 255)
    }

    /// Pack variable bytes of `row` into 4-bit nibbles.
    #[inline]
    pub(crate) fn encode(&self, row: &[u8], alpha: &Alpha16, out: &mut Vec<u8>) {
        let vl = usize::from(self.var_len);
        let mut k = 0usize;
        while k + 1 < vl {
            let n0 = alpha.inv[usize::from(row[usize::from(self.var_positions[k])])];
            let n1 = alpha.inv[usize::from(row[usize::from(self.var_positions[k + 1])])];
            out.push(n0 | (n1 << 4));
            k += 2;
        }
        if k < vl {
            out.push(alpha.inv[usize::from(row[usize::from(self.var_positions[k])])]);
        }
    }

    /// Preloaded-register SIMD decode for `var_len <= 32` and `total_len <= 48` (e.g. 36B UUIDs).
    #[inline(always)]
    pub(crate) fn decode_fast_simd<S: Simd>(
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
    pub(crate) fn decode_simd<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        regs: NibbleSimdRegs<S>,
        alpha: &Alpha16,
        dst: &mut [u8],
    ) {
        let vl = usize::from(self.var_len);
        let tlen = usize::from(self.total_len);
        let n_chunks = tlen.div_ceil(16);
        let req = n_chunks * 16;

        let mut var_buf = [0u8; 64];
        decode_nibble16_simd(simd, comp, vl, regs, alpha, &mut var_buf);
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

/// Fused sample telemetry reused across anchor selection and radix discovery (zero redundant
/// sampling passes).
pub(crate) struct RadixSample<'a> {
    pub(crate) rows: Vec<&'a [u8]>,
    pub(crate) byte_mask: [u64; 4],
    pub(crate) distinct_bytes: u32,
    pub(crate) len_hist: [u16; 65],
}

impl<'a> RadixSample<'a> {
    /// Collect a coprime-strided sample of up to 512 rows with byte-presence and length telemetry.
    #[must_use]
    pub(crate) fn from_rows(rows: &[&'a [u8]]) -> Self {
        let sample_n = rows.len().min(512);
        let step = coprime_stride((rows.len() / sample_n.max(1)).max(1));
        let mut sample_rows = Vec::with_capacity(sample_n + 1);
        let mut byte_mask = [0u64; 4];
        let mut len_hist = [0u16; 65];
        for idx in (0..rows.len()).step_by(step) {
            let r = rows[idx];
            sample_rows.push(r);
            if r.len() <= 64 {
                len_hist[r.len()] += 1;
            }
            for &b in r {
                byte_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        let distinct_bytes = mask_popcount(byte_mask);
        Self {
            rows: sample_rows,
            byte_mask,
            distinct_bytes,
            len_hist,
        }
    }
}

/// Candidate 4-bit algebraic radix encoding discovered from a block (clean or PFOR-patched).
pub(crate) enum Radix4Candidate {
    SkeletonNibble16 {
        alpha: Box<Alpha16>,
        skeleton: Box<SkeletonTemplate>,
    },
    Nibble16 {
        alpha: Box<Alpha16>,
    },
}

/// Sample-discovered 6-bit (`Radix64`) candidate (zero full-block scan until committed).
pub(crate) struct Radix64Candidate {
    pub(crate) alpha: Box<Alpha64>,
    pub(crate) high_entropy: bool,
    pub(crate) sample_mask: [u64; 4],
    pub(crate) sample_exact: bool,
}

impl Radix4Candidate {
    /// Discover a 4-bit (`SkeletonNibble16` or `Nibble16`) candidate using fused sample telemetry.
    ///
    /// Supports both clean 100%-matching blocks (`exceptions == None`) and dirty columns where
    /// `>= 95%` of sampled rows match the skeleton/alphabet (outliers isolated in `RadixExceptions`).
    #[must_use]
    pub(crate) fn discover(sample: &RadixSample<'_>, rows: &[&[u8]]) -> Option<Self> {
        if rows.is_empty() || sample.rows.is_empty() {
            return None;
        }
        let n_sample = sample.rows.len();

        // Check whether a single length in `12..=64` accounts for >= 92% of sampled rows.
        let mut best_len = 0usize;
        let mut best_cnt = 0usize;
        for (len, &cnt) in sample.len_hist.iter().enumerate().skip(12) {
            let c = usize::from(cnt);
            if c > best_cnt {
                best_cnt = c;
                best_len = len;
            }
        }
        let skel_viable = best_cnt * 100 >= n_sample * 92;

        // Fast O(1) reject for prose/JSON/UTF-8 columns with wide byte alphabets and no skeleton.
        if !skel_viable && sample.distinct_bytes > 48 {
            return None;
        }

        if skel_viable
            && let Some((alpha, skeleton)) = discover_skeleton(&sample.rows, rows, best_len)
        {
            return Some(Self::SkeletonNibble16 {
                alpha: Box::new(alpha),
                skeleton: Box::new(skeleton),
            });
        }

        if sample.distinct_bytes <= 16 {
            // Fast exact path: try to cover 100% of rows within <= 16 bytes so clean blocks get
            // zero exceptions even when a rare alphabet digit was absent from the 512-row sample.
            let mut full_mask = sample.byte_mask;
            let mut all_fit = true;
            for &r in rows {
                for &b in r {
                    full_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
                if mask_popcount(full_mask) > 16 {
                    all_fit = false;
                    break;
                }
            }
            if all_fit {
                return Some(Self::Nibble16 {
                    alpha: Box::new(Alpha16::from_mask(full_mask)),
                });
            }
        }

        // Dirty-column PFOR fallback (17..=48 distinct sample bytes, or a clean sample with rare
        // dirty rows): take top-16 bytes from the sample and require >= 95% row coverage.
        if sample.distinct_bytes <= 48 && rows.len() >= 16 {
            let mut counts = [0u32; 256];
            for &r in &sample.rows {
                for &b in r {
                    counts[usize::from(b)] += 1;
                }
            }
            let alpha = Alpha16::from_mask(top_k_mask::<16>(&counts));
            let covered = sample.rows.iter().filter(|&&r| alpha.covers(r)).count();
            if covered * 100 >= n_sample * 95 {
                return Some(Self::Nibble16 {
                    alpha: Box::new(alpha),
                });
            }
        }

        None
    }
}

/// Sample-only `Radix64` discovery (zero full-block byte scan).
///
/// Fast-rejects in `O(1)` when `sample.distinct_bytes > 96`, estimates bigram entropy on the
/// already-collected sample rows, and builds either an exact `<= 64`-byte alphabet or a PFOR
/// top-64 alphabet covering `>= 95%` of sampled rows.
#[must_use]
pub(crate) fn discover_radix64_sample(sample: &RadixSample<'_>) -> Option<Radix64Candidate> {
    if sample.rows.is_empty() || sample.distinct_bytes > 96 {
        return None;
    }

    let (alpha, sample_exact, alpha_size) = if sample.distinct_bytes <= 64 {
        (
            Alpha64::from_mask(sample.byte_mask),
            true,
            sample.distinct_bytes,
        )
    } else {
        let mut counts = [0u32; 256];
        for &r in &sample.rows {
            for &b in r {
                counts[usize::from(b)] += 1;
            }
        }
        let alpha = Alpha64::from_mask(top_k_mask::<64>(&counts));
        let covered = sample.rows.iter().filter(|&&r| alpha.covers(r)).count();
        if covered * 100 < sample.rows.len() * 95 {
            return None;
        }
        (alpha, false, 64)
    };

    // 4096-bit hashed bigram bloom filter for entropy check (Base64/Base62/ULID vs ASCII prose).
    let mut seen_bi = [0u64; 64];
    let mut bi_total = 0usize;
    let mut bi_distinct = 0usize;
    for &r in &sample.rows {
        for w in r.windows(2) {
            let h = ((usize::from(w[0]) * 131) ^ usize::from(w[1])) & 4095;
            let bit = 1u64 << (h & 63);
            if (seen_bi[h >> 6] & bit) == 0 {
                seen_bi[h >> 6] |= bit;
                bi_distinct += 1;
            }
            bi_total += 1;
        }
    }
    if bi_total == 0 {
        return None;
    }
    let high_entropy =
        alpha_size >= 24 && bi_total >= 256 && bi_distinct * 100 >= bi_total.min(3000) * 55;
    Some(Radix64Candidate {
        alpha: Box::new(alpha),
        high_entropy,
        sample_mask: sample.byte_mask,
        sample_exact,
    })
}

/// Before encoding a committed `Radix64` candidate whose sample saw `< 64` distinct bytes,
/// absorb any remaining valid alphabet characters up to 64 so clean columns with a rare 63rd
/// character stay zero-exception.
#[must_use]
pub(crate) fn refine_radix64_alpha(cand: Radix64Candidate, rows: &[&[u8]]) -> Box<Alpha64> {
    if !cand.sample_exact || mask_popcount(cand.sample_mask) >= 64 {
        return cand.alpha;
    }
    let mut full_mask = cand.sample_mask;
    for &r in rows {
        let mut next_mask = full_mask;
        for &b in r {
            next_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        if mask_popcount(next_mask) <= 64 {
            full_mask = next_mask;
            if mask_popcount(full_mask) == 64 {
                break;
            }
        }
    }
    Box::new(Alpha64::from_mask(full_mask))
}

fn discover_skeleton(
    sample: &[&[u8]],
    rows: &[&[u8]],
    len: usize,
) -> Option<(Alpha16, SkeletonTemplate)> {
    let matching_len: Vec<&[u8]> = sample.iter().copied().filter(|r| r.len() == len).collect();
    if matching_len.is_empty() {
        return None;
    }
    let n_ml = matching_len.len();
    let min_const_match = (n_ml * 98).div_ceil(100);

    let mut const_mask = 0u64;
    let mut template_bytes = [0u8; 64];
    let mut const_cnt = 0usize;
    for pos in 0..len {
        // Test candidate constant bytes from up to the first 3 length-matching rows so a dirty
        // row 0 never breaks delimiter detection.
        let mut found = None;
        for &probe_row in matching_len.iter().take(3) {
            let cand = probe_row[pos];
            if matching_len.iter().filter(|r| r[pos] == cand).count() >= min_const_match {
                found = Some(cand);
                break;
            }
        }
        if let Some(b0) = found {
            const_mask |= 1u64 << pos;
            template_bytes[pos] = b0;
            const_cnt += 1;
        }
    }
    if const_cnt < 3 || const_cnt >= len - 4 {
        return None;
    }

    let skeleton = SkeletonTemplate::from_parts(len as u8, template_bytes, const_mask);

    // Collect variable-position byte frequencies across delimiter-matching sampled rows.
    let mut vmask = [0u64; 4];
    let mut vcounts = [0u32; 256];
    let mut delim_matches = 0usize;
    for &r in &matching_len {
        let mut m = const_mask;
        let mut ok = true;
        while m != 0 {
            let pos = m.trailing_zeros() as usize;
            if r[pos] != template_bytes[pos] {
                ok = false;
                break;
            }
            m &= m - 1;
        }
        if !ok {
            continue;
        }
        delim_matches += 1;
        for &vp in &skeleton.var_positions[..usize::from(skeleton.var_len)] {
            let b = r[usize::from(vp)];
            vmask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            vcounts[usize::from(b)] += 1;
        }
    }
    if delim_matches * 100 < sample.len() * 92 {
        return None;
    }

    let v_distinct = mask_popcount(vmask);
    if v_distinct <= 16 {
        // Absorb any rare valid variable bytes up to 16 from clean skeleton-matching rows so
        // clean columns never suffer spurious exceptions.
        if v_distinct < 16 {
            let max_scan_outliers = rows.len() / 16;
            let mut outliers = 0usize;
            for &r in rows {
                if r.len() != len {
                    outliers += 1;
                    if outliers > max_scan_outliers {
                        return None;
                    }
                    continue;
                }
                let mut m = const_mask;
                let mut ok = true;
                while m != 0 {
                    let pos = m.trailing_zeros() as usize;
                    if r[pos] != template_bytes[pos] {
                        ok = false;
                        break;
                    }
                    m &= m - 1;
                }
                if !ok {
                    outliers += 1;
                    if outliers > max_scan_outliers {
                        return None;
                    }
                    continue;
                }
                let mut next_mask = vmask;
                for &vp in &skeleton.var_positions[..usize::from(skeleton.var_len)] {
                    let b = r[usize::from(vp)];
                    next_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
                if mask_popcount(next_mask) <= 16 {
                    vmask = next_mask;
                    if mask_popcount(vmask) == 16 {
                        break;
                    }
                } else {
                    outliers += 1;
                    if outliers > max_scan_outliers {
                        return None;
                    }
                }
            }
        }
        return Some((Alpha16::from_mask(vmask), skeleton));
    }

    if v_distinct <= 48 && rows.len() >= 16 {
        let alpha = Alpha16::from_mask(top_k_mask::<16>(&vcounts));
        let covered = sample
            .iter()
            .filter(|&&r| skeleton.matches_row(r, &alpha))
            .count();
        if covered * 100 >= sample.len() * 95 {
            return Some((alpha, skeleton));
        }
    }

    None
}

/// Build a 256-bit mask of the `K` most frequent non-zero bytes (deterministic tie-break by byte).
fn top_k_mask<const K: usize>(counts: &[u32; 256]) -> [u64; 4] {
    let mut pairs: [(u32, u8); 256] = std::array::from_fn(|i| (counts[i], i as u8));
    pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut mask = [0u64; 4];
    for &(cnt, b) in pairs.iter().take(K) {
        if cnt == 0 {
            break;
        }
        mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    mask
}

#[inline]
pub(crate) fn mask_popcount(mask: [u64; 4]) -> u32 {
    mask.iter().map(|m| m.count_ones()).sum()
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

/// Pure `fearless_simd` pre-filter + exact verifier for compressed-domain `Nibble16` `contains`.
#[inline(always)]
#[must_use]
pub(crate) fn nibble16_compressed_contains_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    decoded_len: usize,
    needle: &[u8],
    alpha: &Alpha16,
    pat: NibbleNeedleSimd<S>,
) -> bool {
    if needle.len() < 3 || decoded_len < needle.len() {
        return nibble16_compressed_contains(comp, decoded_len, needle, alpha);
    }
    if comp.len() == 16 || comp.len() == 32 {
        let v0 = u8x16::from_slice(simd, &comp[0..16]);
        let mut m0 = v0.simd_eq(pat.pat_even0);
        if pat.has_odd {
            m0 |= v0.simd_eq(pat.pat_odd0);
        }
        if comp.len() == 32 {
            let v1 = u8x16::from_slice(simd, &comp[16..32]);
            m0 |= v1.simd_eq(pat.pat_even0);
            if pat.has_odd {
                m0 |= v1.simd_eq(pat.pat_odd0);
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
        } else {
            if m0.to_bitmask() == 0 {
                return false;
            }
            if pat.has_pair2 {
                let m1 = v0.simd_eq(pat.pat_even1) | v0.simd_eq(pat.pat_odd1);
                if m1.to_bitmask() == 0 {
                    return false;
                }
            }
        }
    }
    nibble16_compressed_contains(comp, decoded_len, needle, alpha)
}

/// Exact compressed-domain `Nibble16` substring scan across even and odd nibble alignments.
#[inline]
#[must_use]
pub(crate) fn nibble16_compressed_contains(
    comp: &[u8],
    rlen: usize,
    needle: &[u8],
    alpha: &Alpha16,
) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > rlen || !alpha.covers(needle) {
        return false;
    }
    let max_pos = rlen - needle.len();
    let first_nib = alpha.inv[usize::from(needle[0])];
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
                if nn != alpha.inv[usize::from(nb_target)] {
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
    fn nibble16_roundtrip_all_lengths() {
        let hex: Vec<&[u8]> = vec![
            b"0123456789abcdef0123456789abcdef",
            b"fedcba9876543210fedcba9876543210",
            b"deadbeefcafebabe0123456789abcdef",
            b"00112233445566778899aabbccddeeff",
        ];
        let sample = RadixSample::from_rows(&hex);
        let Some(Radix4Candidate::Nibble16 { alpha }) = Radix4Candidate::discover(&sample, &hex)
        else {
            panic!("hex rows should discover uniform Nibble16");
        };

        let full =
            b"0123456789abcdefdeadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff";
        for len in 1..=full.len() {
            let src = &full[..len];
            let mut packed = Vec::new();
            alpha.encode(src, &mut packed);
            assert!(alpha.is_canonical(&packed, len, alpha.digits()));
            packed.resize(packed.len() + 32, 0);
            let mut dst = vec![0u8; len + 64];
            dispatch!(Level::new(), simd => {
                let regs = NibbleSimdRegs::load(simd, &alpha);
                decode_nibble16_simd(simd, &packed, len, regs, &alpha, &mut dst);
            });
            assert_eq!(&dst[..len], src, "nibble16 mismatch at len={len}");
        }
    }

    #[test]
    fn radix64_roundtrip_all_lengths() {
        let b64: Vec<&[u8]> = vec![
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            b"9876543210zyxwvutsrqponmlkjihgfedcbaZYXWVUTSRQPONMLKJIHGFEDCBA/+",
        ];
        let sample = RadixSample::from_rows(&b64);
        let Some(cand) = discover_radix64_sample(&sample) else {
            panic!("base64 rows should discover uniform Radix64");
        };
        let full =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/0123456789abcdef";
        for len in 1..=full.len() {
            let src = &full[..len];
            let mut packed = Vec::new();
            cand.alpha.encode(src, &mut packed);
            let comp_len = packed.len();
            assert!(cand.alpha.is_canonical(&packed, len, cand.alpha.digits()));
            packed.resize(comp_len + 32, 0);
            let mut dst = vec![0u8; len + 64];
            dispatch!(Level::new(), simd => {
                let regs = Radix64SimdRegs::load(simd, &cand.alpha);
                decode_radix64_simd(simd, &packed, comp_len, len, regs, &cand.alpha, &mut dst);
            });
            assert_eq!(&dst[..len], src, "radix64 mismatch at len={len}");
        }
    }

    #[test]
    fn skeleton_wire_rejects_invalid_mask() {
        let mut wire = vec![8u8];
        wire.extend_from_slice(&(1u64 << 10).to_le_bytes());
        wire.push(b'-');
        let mut r = WireReader::new(&wire);
        assert!(matches!(
            SkeletonTemplate::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn radix_exceptions_wire_roundtrip_and_rejects_unsorted() {
        let ex = RadixExceptions {
            row_ids: vec![2, 17, 40],
            offsets: vec![0, 3, 3, 7],
            data: b"N/Anull".to_vec(),
        };
        let mut wire = Vec::new();
        ex.write_wire(&mut wire);
        assert_eq!(wire.len(), ex.wire_bytes());
        let mut r = WireReader::new(&wire);
        let rt = RadixExceptions::read_wire(&mut r, 64).expect("valid exceptions");
        r.finish().expect("no trailing bytes");
        assert_eq!(rt.get(2), Some(&b"N/A"[..]));
        assert_eq!(rt.get(17), Some(&b""[..]));
        assert_eq!(rt.get(40), Some(&b"null"[..]));
        assert_eq!(rt.get(3), None);

        // Unsorted row_ids must be rejected.
        let bad = RadixExceptions {
            row_ids: vec![10, 5],
            offsets: vec![0, 1, 2],
            data: b"ab".to_vec(),
        };
        let mut bad_wire = Vec::new();
        bad.write_wire(&mut bad_wire);
        let mut br = WireReader::new(&bad_wire);
        assert!(matches!(
            RadixExceptions::read_wire(&mut br, 64),
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
