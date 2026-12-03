//! Bounded-alphabet portable-SIMD radix codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`)
//! with optional PFOR-style sparse exception patching ([`RadixExceptions`]).
//!
//! Submodules:
//! - [`encode`]: Sample telemetry, alphabet/skeleton discovery, and PFOR-patched row encoding.
//! - [`decode`]: Preloaded-register `fearless_simd` nibble, skeleton, and 6-bit decoders.
//! - [`query`]: Compressed-domain `Nibble16` SIMD pre-filtering and exact substring matching.

mod decode;
mod encode;
mod query;

pub(crate) use decode::{
    NibbleSimdRegs, Radix64SimdRegs, SkeletonSimdRegs, decode_nibble16_simd, decode_radix64_simd,
};
pub(crate) use encode::{
    Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample, discover_radix64_sample,
    encode_with_pfor_exceptions, radix64_beats_ceiling, refine_radix64_alpha,
};
pub(crate) use query::{NibbleNeedleSimd, nibble16_compressed_contains_simd};

use crate::errors::CodecError;
use crate::util::wire::{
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
        let alpha = reader.read_array::<N>()?;
        let mut seen = [false; 256];
        let mut digits = 0usize;
        while digits < N && !seen[usize::from(alpha[digits])] {
            seen[usize::from(alpha[digits])] = true;
            digits += 1;
        }
        if alpha[digits..].iter().any(|&b| b != 0) {
            return Err(CodecError::CorruptBlock {
                detail: "alphabet has non-zero entries after first duplicate",
            });
        }
        Ok(Self::from_alpha(alpha))
    }
}

impl Alpha16 {
    /// Decode the single byte at logical character index `i` directly from a 4-bit nibble slice.
    #[inline(always)]
    #[must_use]
    pub(crate) fn byte_at(&self, comp: &[u8], i: usize) -> u8 {
        let nib = (comp[i >> 1] >> ((i & 1) * 4)) & 0x0F;
        self.alpha[usize::from(nib)]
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
    /// Decode the single byte at logical character index `i` directly from a 6-bit packed slice.
    #[inline(always)]
    #[must_use]
    pub(crate) fn byte_at(&self, comp: &[u8], i: usize) -> u8 {
        let bit = (i as u64) * 6;
        let byte_idx = (bit >> 3) as usize;
        let shift = (bit & 7) as u32;
        let lo = u16::from(comp[byte_idx]);
        let hi = u16::from(comp.get(byte_idx + 1).copied().unwrap_or(0));
        let digit = usize::from(((lo | (hi << 8)) >> shift) & 0x3F);
        self.alpha[digit]
    }

    /// True iff `comp` (`(n * 6).div_ceil(8)` bytes) holds `n` canonical 6-bit digits `< digits`
    /// with zero trailing padding bits.
    #[must_use]
    pub(crate) fn is_canonical(&self, comp: &[u8], n: usize, digits: usize) -> bool {
        let tail_bits = (((n as u64) * 6) & 7) as u32;
        if tail_bits != 0 && comp.last().is_some_and(|&b| b >> tail_bits != 0) {
            return false;
        }
        digits >= 64
            || (0..n).all(|i| {
                let bit = (i as u64) * 6;
                let byte_idx = (bit >> 3) as usize;
                let shift = (bit & 7) as u32;
                let lo = u16::from(comp[byte_idx]);
                let hi = u16::from(comp.get(byte_idx + 1).copied().unwrap_or(0));
                usize::from(((lo | (hi << 8)) >> shift) & 0x3F) < digits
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
        let skel = Self::from_parts(total_len, template_bytes, const_mask);
        if skel.var_len == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton template has zero variable positions",
            });
        }
        Ok(skel)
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
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;
    use crate::util::bytes::slice_contains;

    #[test]
    fn nibble16_roundtrip_all_lengths() {
        let hex: Vec<&[u8]> = vec![
            b"0123456789abcdef0123456789abcdef",
            b"fedcba9876543210fedcba9876543210",
            b"deadbeefcafebabe0123456789abcdef",
            b"00112233445566778899aabbccddeeff",
        ];
        let sample = RadixSample::from_rows(hex.as_slice());
        let Some(Radix4Candidate::Nibble16 { alpha }) =
            Radix4Candidate::discover(&sample, &hex.as_slice())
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
            for (i, &b) in src.iter().enumerate() {
                assert_eq!(alpha.byte_at(&packed, i), b);
            }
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
    fn skeleton_decode_row_simd_all_length_boundaries() {
        let alpha = Alpha16::from_alpha(*b"0123456789abcdef");
        // Cover var_len <= 30 (previously hit scalar fallback), exact fast-path ceiling
        // (var_len == 32, total_len == 48), and general 64B scatter (> 32 var / > 48 total).
        let shapes: &[(usize, usize)] = &[
            (16, 12),
            (24, 19),
            (32, 30),
            (36, 32),
            (48, 32),
            (48, 33),
            (49, 32),
            (54, 46),
            (64, 56),
            (64, 63),
        ];
        for &(total_len, var_len) in shapes {
            let const_count = total_len - var_len;
            let mut template_bytes = [0u8; 64];
            let mut const_mask = 0u64;
            // Spread constant delimiters across the row (including chunk boundaries 15/16/32/48).
            let mut placed = 0usize;
            for (i, slot) in template_bytes.iter_mut().enumerate().take(total_len) {
                if placed < const_count && (i % (total_len / const_count.max(1)).max(1) == 0) {
                    const_mask |= 1u64 << i;
                    *slot = b'-';
                    placed += 1;
                }
            }
            for i in (0..total_len).rev() {
                if placed == const_count {
                    break;
                }
                if ((const_mask >> i) & 1) == 0 {
                    const_mask |= 1u64 << i;
                    template_bytes[i] = b':';
                    placed += 1;
                }
            }
            let skel = SkeletonTemplate::from_parts(total_len as u8, template_bytes, const_mask);
            assert_eq!(usize::from(skel.var_len), var_len);

            let mut row = Vec::with_capacity(total_len);
            let mut v = 0usize;
            for (i, &tb) in template_bytes.iter().enumerate().take(total_len) {
                if ((const_mask >> i) & 1) != 0 {
                    row.push(tb);
                } else {
                    row.push(alpha.alpha[(v * 7 + 3) % 16]);
                    v += 1;
                }
            }
            assert!(skel.matches_row(&row, &alpha));

            let mut packed = Vec::new();
            skel.encode(&row, &alpha, &mut packed);
            packed.resize(packed.len() + 32, 0);

            // Both padded dst (64B) and exact unpadded dst (total_len) must decode bit-exact.
            let mut padded_dst = [0xAAu8; 64];
            let mut exact_dst = vec![0x55u8; total_len];
            dispatch!(Level::new(), simd => {
                let regs = NibbleSimdRegs::load(simd, &alpha);
                let skel_regs = SkeletonSimdRegs::load(simd, &skel);
                assert_eq!(skel_regs.fast, var_len <= 32 && total_len <= 48);
                skel.decode_row_simd(simd, &packed, regs, skel_regs, &alpha, &mut padded_dst);
                skel.decode_row_simd(simd, &packed, regs, skel_regs, &alpha, &mut exact_dst);
            });
            assert_eq!(
                &padded_dst[..total_len],
                row.as_slice(),
                "padded mismatch for total_len={total_len}, var_len={var_len}"
            );
            assert_eq!(
                exact_dst.as_slice(),
                row.as_slice(),
                "exact mismatch for total_len={total_len}, var_len={var_len}"
            );
        }
    }

    #[test]
    fn nibble16_compressed_contains_simd_all_lengths_and_boundaries() {
        let alpha = Alpha16::from_alpha(*b"0123456789abcdef");
        // Deterministic non-repeating hex stream of length 140 (covers comp.len() up to 70).
        let mut stream = Vec::with_capacity(140);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..140 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            stream.push(alpha.alpha[((state >> 60) as usize) & 0x0F]);
        }

        // Cover comp.len() across <16, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 64, 65 (odd & even rlen).
        let rlens = [
            15usize, 16, 31, 32, 33, 34, 35, 45, 46, 47, 48, 61, 62, 63, 64, 65, 66, 94, 95, 96,
            97, 98, 127, 128, 129, 130,
        ];
        for &rlen in &rlens {
            let row = &stream[..rlen];
            let mut packed = Vec::new();
            alpha.encode(row, &mut packed);

            // Collect needles covering start, 16B compressed-chunk crossings (decoded ~30..34,
            // ~62..66, ~94..98), very tail bytes, and odd-length trailing-nibble traps (appending
            // alpha[0] == b'0' after the last real byte).
            let mut needles: Vec<Vec<u8>> = vec![
                b"0".to_vec(),
                b"f".to_vec(),
                b"00".to_vec(),
                b"ff".to_vec(),
                b"dead".to_vec(),
                b"0123456".to_vec(),
                [row[rlen - 1], alpha.alpha[0]].to_vec(),
                [row[rlen - 2], row[rlen - 1], alpha.alpha[0]].to_vec(),
            ];
            for nlen in [1usize, 2, 3, 4, 5, 7, 16] {
                if nlen <= rlen {
                    for raw_pos in [0usize, 1, rlen / 2, 30, 31, 32, 62, 63, rlen - nlen] {
                        let pos = raw_pos.min(rlen - nlen);
                        needles.push(row[pos..pos + nlen].to_vec());
                    }
                }
            }

            dispatch!(Level::new(), simd => {
                for needle in &needles {
                    let pat = NibbleNeedleSimd::prepare(simd, needle, &alpha, true);
                    let got = nibble16_compressed_contains_simd(
                        simd,
                        &packed,
                        rlen,
                        needle,
                        &alpha,
                        pat,
                    );
                    let want = slice_contains(row, needle);
                    assert_eq!(
                        got, want,
                        "nibble16_compressed_contains_simd mismatch at rlen={rlen} (comp={}) needle={:?}",
                        packed.len(),
                        std::str::from_utf8(needle)
                    );
                }
            });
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
            for (i, &b) in src.iter().enumerate() {
                assert_eq!(cand.alpha.byte_at(&packed, i), b);
            }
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
