//! Prototype 2 (`SwizzlePack-VL`): Variable-Length 1..=4B Register-Swizzle with 4-Code SIMD Compaction.
//!
//! Eliminates FOQ's 4-byte phase-alignment limitation WITHOUT reverting to scalar FSST pointer-chasing:
//! - Top 64 hot 1..=4B symbols live in SIMD registers (`u8x32::concat_swizzle_dyn` -> `vqtbl4q_u8`).
//! - Codes `64..255` are 191 L1d 1..=4B symbols; code `255` is escape literal.
//! - Groups of 4 variable-length symbols are compacted into contiguous bytes via ONE `u8x16::swizzle_dyn`
//!   using a compile-time 256-entry permutation table `COMPACT_PERM[sig]`, cutting loop-carried pointer
//!   updates by 4x-16x vs FSST.
//! - Per-row mode byte selects `SwizzleVL`, `Nibble16` (2:1 hex/digits), or `Raw` (1:1 ceiling).

use std::collections::HashMap;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32, u16x8, u32x4};

const fn build_compact_tables() -> ([[u8; 16]; 256], [u8; 256]) {
    let mut perms = [[16u8; 16]; 256];
    let mut lens = [0u8; 256];
    let mut sig = 0usize;
    while sig < 256 {
        let l0 = (sig & 3) + 1;
        let l1 = ((sig >> 2) & 3) + 1;
        let l2 = ((sig >> 4) & 3) + 1;
        let l3 = ((sig >> 6) & 3) + 1;
        let mut out = 0usize;
        let mut k = 0usize;
        while k < l0 {
            perms[sig][out] = k as u8;
            out += 1;
            k += 1;
        }
        k = 0;
        while k < l1 {
            perms[sig][out] = (4 + k) as u8;
            out += 1;
            k += 1;
        }
        k = 0;
        while k < l2 {
            perms[sig][out] = (8 + k) as u8;
            out += 1;
            k += 1;
        }
        k = 0;
        while k < l3 {
            perms[sig][out] = (12 + k) as u8;
            out += 1;
            k += 1;
        }
        lens[sig] = out as u8;
        sig += 1;
    }
    (perms, lens)
}

const COMPACT_TABLES: ([[u8; 16]; 256], [u8; 256]) = build_compact_tables();
pub(crate) const COMPACT_PERM: &[[u8; 16]; 256] = &COMPACT_TABLES.0;
pub(crate) const COMPACT_LEN: &[u8; 256] = &COMPACT_TABLES.1;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowMode {
    Swizzle = 0,
    Nibble16 = 1,
    Raw = 2,
}

/// Encoded `SwizzlePack-VL` block.
#[derive(Debug, Clone)]
pub struct SwizzlePackBlock {
    /// Register-resident top-64 symbol bytes transposed (low 32 & high 32 per byte lane).
    pub hot_b0: [u8; 64],
    pub hot_b1: [u8; 64],
    pub hot_b2: [u8; 64],
    pub hot_b3: [u8; 64],
    /// `len - 1` (`0..=3`) for each of the 64 hot symbols.
    pub hot_lm1: [u8; 64],
    /// Full 256-entry L1d symbol table (`u32` little-endian bytes + `len - 1`).
    pub sym_words: [u32; 256],
    pub sym_lm1: [u8; 256],
    pub n_symbols: usize,
    /// Learned 16-byte Nibble alphabet.
    pub nibble_alpha: [u8; 16],
    pub num_rows: usize,
    pub row_lens: Vec<u32>,
    pub row_modes: Vec<u8>,
    pub row_payload_offsets: Vec<u32>,
    pub payload: Vec<u8>,
    pub serialized_bytes: usize,
}

impl SwizzlePackBlock {
    /// Train a 255-symbol (1..=4B) table ranked so the top 64 hot symbols sit in codes `0..64`.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let stride = (total_raw / (128 * 1024)).max(1);

        let mut byte_counts = [0u64; 256];
        let mut sub_counts: HashMap<([u8; 4], u8), u32> = HashMap::with_capacity(16384);
        let mut sample_rows = Vec::new();
        for (idx, &row) in rows.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            sample_rows.push(row);
            for &b in row {
                byte_counts[usize::from(b)] += 1;
            }
            let n = row.len();
            for i in 0..n {
                for l in 2usize..=4 {
                    if i + l <= n {
                        let mut k = [0u8; 4];
                        k[..l].copy_from_slice(&row[i..i + l]);
                        *sub_counts.entry((k, l as u8)).or_insert(0) += 1;
                    }
                }
            }
        }
        if sample_rows.is_empty() {
            sample_rows.extend_from_slice(rows);
        }

        // Learn 16-byte Nibble alphabet (for hex/UUID/digits bypass)
        let mut b_order: Vec<(u64, u8)> = byte_counts
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        b_order.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let mut nibble_alpha = [0u8; 16];
        let mut nibble_inv = [255u8; 256];
        for (i, &(_, b)) in b_order.iter().take(16).enumerate() {
            nibble_alpha[i] = b;
            nibble_inv[usize::from(b)] = i as u8;
        }

        let mut cands: Vec<(i64, [u8; 4], u8)> = sub_counts
            .into_iter()
            .filter_map(|((k, l), c)| {
                let gain = i64::from(c) * i64::from(l - 1) - i64::from(l + 1);
                if gain > 0 { Some((gain, k, l)) } else { None }
            })
            .collect();
        for &(c, b) in &b_order {
            if c >= 2 {
                cands.push((c as i64, [b, 0, 0, 0], 1));
            }
        }
        cands.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        let mut initial_syms: Vec<([u8; 4], u8)> = Vec::with_capacity(255);
        for (_, k, l) in cands.into_iter().take(255) {
            initial_syms.push((k, l));
        }

        let initial_lut = build_encoder_lut(&initial_syms);
        let mut usage = vec![0u64; initial_syms.len()];
        let mut tmp_codes = Vec::with_capacity(256);
        for &row in &sample_rows {
            encode_greedy_4b(row, &initial_lut, &mut tmp_codes);
            let mut i = 0;
            while i < tmp_codes.len() {
                let c = tmp_codes[i];
                if c == 255 {
                    i += 2;
                } else {
                    usage[usize::from(c)] += 1;
                    i += 1;
                }
            }
        }

        // Re-order symbols by actual usage descending -> top 64 go to register-resident 0..64!
        let mut order: Vec<usize> = (0..initial_syms.len()).collect();
        order.sort_unstable_by(|&a, &b| usage[b].cmp(&usage[a]));
        let final_syms: Vec<([u8; 4], u8)> = order.into_iter().map(|i| initial_syms[i]).collect();
        let final_lut = build_encoder_lut(&final_syms);

        let mut hot_b0 = [0u8; 64];
        let mut hot_b1 = [0u8; 64];
        let mut hot_b2 = [0u8; 64];
        let mut hot_b3 = [0u8; 64];
        let mut hot_lm1 = [0u8; 64];
        let mut sym_words = [0u32; 256];
        let mut sym_lm1 = [0u8; 256];
        let mut dict_bytes = 2usize;

        for (i, &(k, l)) in final_syms.iter().enumerate() {
            sym_words[i] = u32::from_le_bytes(k);
            sym_lm1[i] = l - 1;
            dict_bytes += 1 + usize::from(l);
            if i < 64 {
                hot_b0[i] = k[0];
                hot_b1[i] = k[1];
                hot_b2[i] = k[2];
                hot_b3[i] = k[3];
                hot_lm1[i] = l - 1;
            }
        }

        let mut payload = Vec::with_capacity(total_raw / 2 + 64);
        let mut row_lens = Vec::with_capacity(rows.len());
        let mut row_modes = Vec::with_capacity(rows.len());
        let mut row_payload_offsets = Vec::with_capacity(rows.len() + 1);

        for &row in rows {
            row_lens.push(row.len() as u32);
            row_payload_offsets.push(payload.len() as u32);
            if row.is_empty() {
                row_modes.push(RowMode::Raw as u8);
                continue;
            }

            let can_nibble =
                row.len() >= 8 && row.iter().all(|&b| nibble_inv[usize::from(b)] != 255);
            let nib_len = row.len().div_ceil(2);

            encode_greedy_4b(row, &final_lut, &mut tmp_codes);
            if can_nibble && nib_len <= tmp_codes.len() && nib_len < row.len() {
                row_modes.push(RowMode::Nibble16 as u8);
                let mut i = 0;
                while i + 1 < row.len() {
                    let n0 = nibble_inv[usize::from(row[i])];
                    let n1 = nibble_inv[usize::from(row[i + 1])];
                    payload.push(n0 | (n1 << 4));
                    i += 2;
                }
                if i < row.len() {
                    payload.push(nibble_inv[usize::from(row[i])]);
                }
            } else if tmp_codes.len() < row.len() {
                row_modes.push(RowMode::Swizzle as u8);
                payload.extend_from_slice(&tmp_codes);
            } else {
                row_modes.push(RowMode::Raw as u8);
                payload.extend_from_slice(row);
            }
        }
        row_payload_offsets.push(payload.len() as u32);

        let serialized_bytes =
            12 + dict_bytes + 16 + rows.len() * 4 + rows.len().div_ceil(4) + payload.len();

        Self {
            hot_b0,
            hot_b1,
            hot_b2,
            hot_b3,
            hot_lm1,
            sym_words,
            sym_lm1,
            n_symbols: final_syms.len(),
            nibble_alpha,
            num_rows: rows.len(),
            row_lens,
            row_modes,
            row_payload_offsets,
            payload,
            serialized_bytes,
        }
    }

    /// Decode entire block sequentially with `fearless_simd` register-LUT + 4-code compaction.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        dispatch!(Level::new(), simd => self.decode_all_simd(simd, out, row_offsets));
    }

    #[inline(always)]
    fn decode_all_simd<S: Simd>(&self, simd: S, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let total_out: usize = self.row_lens.iter().map(|&l| l as usize).sum();
        out.clear();
        out.resize(total_out + 64, 0);
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);

        let b0_lo = u8x32::from_slice(simd, &self.hot_b0[0..32]);
        let b0_hi = u8x32::from_slice(simd, &self.hot_b0[32..64]);
        let b1_lo = u8x32::from_slice(simd, &self.hot_b1[0..32]);
        let b1_hi = u8x32::from_slice(simd, &self.hot_b1[32..64]);
        let b2_lo = u8x32::from_slice(simd, &self.hot_b2[0..32]);
        let b2_hi = u8x32::from_slice(simd, &self.hot_b2[32..64]);
        let b3_lo = u8x32::from_slice(simd, &self.hot_b3[0..32]);
        let b3_hi = u8x32::from_slice(simd, &self.hot_b3[32..64]);
        let lm_lo = u8x32::from_slice(simd, &self.hot_lm1[0..32]);
        let lm_hi = u8x32::from_slice(simd, &self.hot_lm1[32..64]);
        let nib_lut = u8x16::from_slice(simd, &self.nibble_alpha);
        let mask_lo = u8x16::splat(simd, 0x0F);
        let v64 = u8x16::splat(simd, 64);
        let v255 = u8x16::splat(simd, 255);

        let mut pos = 0usize;
        for r in 0..self.num_rows {
            let ps = self.row_payload_offsets[r] as usize;
            let pe = self.row_payload_offsets[r + 1] as usize;
            let comp = &self.payload[ps..pe];
            let rlen = self.row_lens[r] as usize;
            let mode = self.row_modes[r];

            if mode == RowMode::Raw as u8 {
                out[pos..pos + rlen].copy_from_slice(comp);
                pos += rlen;
            } else if mode == RowMode::Nibble16 as u8 {
                decode_nibble16_row(
                    simd,
                    comp,
                    rlen,
                    nib_lut,
                    mask_lo,
                    &self.nibble_alpha,
                    &mut out[pos..pos + rlen + 32],
                );
                pos += rlen;
            } else {
                pos = self.decode_swizzle_slice(
                    simd, comp, out, pos, b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi, b3_lo, b3_hi,
                    lm_lo, lm_hi, v64, v255,
                );
            }
            row_offsets.push(pos as u32);
        }
        out.truncate(total_out);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_swizzle_slice<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        out: &mut [u8],
        mut pos: usize,
        b0_lo: u8x32<S>,
        b0_hi: u8x32<S>,
        b1_lo: u8x32<S>,
        b1_hi: u8x32<S>,
        b2_lo: u8x32<S>,
        b2_hi: u8x32<S>,
        b3_lo: u8x32<S>,
        b3_hi: u8x32<S>,
        lm_lo: u8x32<S>,
        lm_hi: u8x32<S>,
        v64: u8x16<S>,
        v255: u8x16<S>,
    ) -> usize {
        let mut i = 0usize;
        let len = comp.len();

        while i + 16 <= len {
            let c16 = u8x16::from_slice(simd, &comp[i..i + 16]);
            if c16.simd_lt(v64).to_bitmask() == 0xFFFF {
                // FAST PATH 1: All 16 codes are register-resident (0..64)! ZERO symbol memory loads!
                let c32 = c16.combine(c16);
                let (b0, _) = b0_lo.concat_swizzle_dyn(b0_hi, c32).split();
                let (b1, _) = b1_lo.concat_swizzle_dyn(b1_hi, c32).split();
                let (b2, _) = b2_lo.concat_swizzle_dyn(b2_hi, c32).split();
                let (b3, _) = b3_lo.concat_swizzle_dyn(b3_hi, c32).split();
                let (lm, _) = lm_lo.concat_swizzle_dyn(lm_hi, c32).split();

                let p01_lo = b0.zip_low(b1).bitcast::<u16x8<S>>();
                let p01_hi = b0.zip_high(b1).bitcast::<u16x8<S>>();
                let p23_lo = b2.zip_low(b3).bitcast::<u16x8<S>>();
                let p23_hi = b2.zip_high(b3).bitcast::<u16x8<S>>();

                let g0 = p01_lo.zip_low(p23_lo).to_bytes();
                let g1 = p01_lo.zip_high(p23_lo).to_bytes();
                let g2 = p01_hi.zip_low(p23_hi).to_bytes();
                let g3 = p01_hi.zip_high(p23_hi).to_bytes();

                let lm_arr: [u8; 16] = *lm;
                let s0 =
                    usize::from(lm_arr[0] | (lm_arr[1] << 2) | (lm_arr[2] << 4) | (lm_arr[3] << 6));
                let s1 =
                    usize::from(lm_arr[4] | (lm_arr[5] << 2) | (lm_arr[6] << 4) | (lm_arr[7] << 6));
                let s2 = usize::from(
                    lm_arr[8] | (lm_arr[9] << 2) | (lm_arr[10] << 4) | (lm_arr[11] << 6),
                );
                let s3 = usize::from(
                    lm_arr[12] | (lm_arr[13] << 2) | (lm_arr[14] << 4) | (lm_arr[15] << 6),
                );

                let l0 = usize::from(COMPACT_LEN[s0]);
                let l1 = usize::from(COMPACT_LEN[s1]);
                let l2 = usize::from(COMPACT_LEN[s2]);
                let l3 = usize::from(COMPACT_LEN[s3]);

                let r0 = g0.swizzle_dyn(u8x16::from_slice(simd, &COMPACT_PERM[s0]));
                let r1 = g1.swizzle_dyn(u8x16::from_slice(simd, &COMPACT_PERM[s1]));
                let r2 = g2.swizzle_dyn(u8x16::from_slice(simd, &COMPACT_PERM[s2]));
                let r3 = g3.swizzle_dyn(u8x16::from_slice(simd, &COMPACT_PERM[s3]));

                let p0 = pos;
                let p1 = p0 + l0;
                let p2 = p1 + l1;
                let p3 = p2 + l2;
                r0.store_slice(&mut out[p0..p0 + 16]);
                r1.store_slice(&mut out[p1..p1 + 16]);
                r2.store_slice(&mut out[p2..p2 + 16]);
                r3.store_slice(&mut out[p3..p3 + 16]);
                pos = p3 + l3;
                i += 16;
                continue;
            }

            if c16.simd_eq(v255).to_bitmask() == 0 {
                // FAST PATH 2: No escapes in 16 codes! Load 4x u32 per group + SIMD compact!
                for grp in 0..4 {
                    let base = i + grp * 4;
                    let c0 = usize::from(comp[base]);
                    let c1 = usize::from(comp[base + 1]);
                    let c2 = usize::from(comp[base + 2]);
                    let c3 = usize::from(comp[base + 3]);

                    let g = u32x4::from_slice(
                        simd,
                        &[
                            self.sym_words[c0],
                            self.sym_words[c1],
                            self.sym_words[c2],
                            self.sym_words[c3],
                        ],
                    )
                    .to_bytes();
                    let sig = usize::from(
                        self.sym_lm1[c0]
                            | (self.sym_lm1[c1] << 2)
                            | (self.sym_lm1[c2] << 4)
                            | (self.sym_lm1[c3] << 6),
                    );
                    let compacted = g.swizzle_dyn(u8x16::from_slice(simd, &COMPACT_PERM[sig]));
                    compacted.store_slice(&mut out[pos..pos + 16]);
                    pos += usize::from(COMPACT_LEN[sig]);
                }
                i += 16;
                continue;
            }

            let end_chunk = i + 16;
            while i < end_chunk {
                let c = comp[i];
                i += 1;
                if c == 255 {
                    if i < len {
                        out[pos] = comp[i];
                        pos += 1;
                        i += 1;
                    }
                } else {
                    let idx = usize::from(c);
                    out[pos..pos + 4].copy_from_slice(&self.sym_words[idx].to_le_bytes());
                    pos += usize::from(self.sym_lm1[idx]) + 1;
                }
            }
        }

        while i < len {
            let c = comp[i];
            i += 1;
            if c == 255 {
                if i < len {
                    out[pos] = comp[i];
                    pos += 1;
                    i += 1;
                }
            } else {
                let idx = usize::from(c);
                out[pos..pos + 4].copy_from_slice(&self.sym_words[idx].to_le_bytes());
                pos += usize::from(self.sym_lm1[idx]) + 1;
            }
        }
        pos
    }

    /// O(1) random access decode of a single row.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let rlen = self.row_lens[row_id] as usize;
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];
        let mode = self.row_modes[row_id];

        out.clear();
        if mode == RowMode::Raw as u8 {
            out.extend_from_slice(comp);
            return;
        }
        out.resize(rlen + 32, 0);
        if mode == RowMode::Nibble16 as u8 {
            dispatch!(Level::new(), simd => {
                let nib_lut = u8x16::from_slice(simd, &self.nibble_alpha);
                let mask_lo = u8x16::splat(simd, 0x0F);
                decode_nibble16_row(simd, comp, rlen, nib_lut, mask_lo, &self.nibble_alpha, out);
            });
            out.truncate(rlen);
            return;
        }
        let mut pos = 0usize;
        let mut i = 0usize;
        let clen = comp.len();
        while i < clen {
            let c = comp[i];
            i += 1;
            if c == 255 {
                if i < clen {
                    out[pos] = comp[i];
                    pos += 1;
                    i += 1;
                }
            } else {
                let idx = usize::from(c);
                out[pos..pos + 4].copy_from_slice(&self.sym_words[idx].to_le_bytes());
                pos += usize::from(self.sym_lm1[idx]) + 1;
            }
        }
        out.truncate(rlen);
    }
}

#[inline(always)]
fn decode_nibble16_row<S: Simd>(
    simd: S,
    comp: &[u8],
    rlen: usize,
    nib_lut: u8x16<S>,
    mask_lo: u8x16<S>,
    alpha: &[u8; 16],
    dst: &mut [u8],
) {
    let mut bi = 0usize;
    let mut oi = 0usize;
    while bi + 16 <= comp.len() && oi + 32 <= dst.len() {
        let p = u8x16::from_slice(simd, &comp[bi..bi + 16]);
        let lo = nib_lut.swizzle_dyn(p & mask_lo);
        let hi = nib_lut.swizzle_dyn(p >> 4);
        lo.zip_low(hi).store_slice(&mut dst[oi..oi + 16]);
        lo.zip_high(hi).store_slice(&mut dst[oi + 16..oi + 32]);
        bi += 16;
        oi += 32;
    }
    while oi < rlen {
        let byte = comp[bi];
        bi += 1;
        dst[oi] = alpha[usize::from(byte & 0x0F)];
        oi += 1;
        if oi < rlen {
            dst[oi] = alpha[usize::from(byte >> 4)];
            oi += 1;
        }
    }
}

struct EncLut4B {
    s1: [u8; 256],
    s2: HashMap<u16, u8>,
    s3: HashMap<u32, u8>,
    s4: HashMap<u32, u8>,
}

fn build_encoder_lut(syms: &[([u8; 4], u8)]) -> EncLut4B {
    let mut s1 = [255u8; 256];
    let mut s2 = HashMap::with_capacity(256);
    let mut s3 = HashMap::with_capacity(256);
    let mut s4 = HashMap::with_capacity(256);
    for (idx, &(k, l)) in syms.iter().enumerate() {
        let c = idx as u8;
        match l {
            1 => s1[usize::from(k[0])] = c,
            2 => {
                s2.insert(u16::from_le_bytes([k[0], k[1]]), c);
            }
            3 => {
                s3.insert(u32::from_le_bytes([k[0], k[1], k[2], 0]), c);
            }
            4 => {
                s4.insert(u32::from_le_bytes(k), c);
            }
            _ => {}
        }
    }
    EncLut4B { s1, s2, s3, s4 }
}

#[inline]
fn encode_greedy_4b(row: &[u8], lut: &EncLut4B, out: &mut Vec<u8>) {
    out.clear();
    let n = row.len();
    let mut i = 0usize;
    while i < n {
        if i + 4 <= n {
            let w4 = u32::from_le_bytes([row[i], row[i + 1], row[i + 2], row[i + 3]]);
            if let Some(&c) = lut.s4.get(&w4) {
                out.push(c);
                i += 4;
                continue;
            }
        }
        if i + 3 <= n {
            let w3 = u32::from_le_bytes([row[i], row[i + 1], row[i + 2], 0]);
            if let Some(&c) = lut.s3.get(&w3) {
                out.push(c);
                i += 3;
                continue;
            }
        }
        if i + 2 <= n {
            let w2 = u16::from_le_bytes([row[i], row[i + 1]]);
            if let Some(&c) = lut.s2.get(&w2) {
                out.push(c);
                i += 2;
                continue;
            }
        }
        let c1 = lut.s1[usize::from(row[i])];
        if c1 != 255 {
            out.push(c1);
        } else {
            out.push(255);
            out.push(row[i]);
        }
        i += 1;
    }
}
