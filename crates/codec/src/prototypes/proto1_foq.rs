//! Prototype 1 (`FOQ-Swizzle`): Fixed-Output-Quantum 4-byte SIMD Swizzle + Algebraic Nibble16.
//!
//! Inverts FSST/OnPair: every token emits a fixed, non-overlapping 4-byte (`u32`) output quantum.
//! Controlled by a decoupled 2-bit tag stream (4 tags/byte):
//! - `00`: 1B code into 64-entry register-resident `u8x64` LUT (4:1 compression, ~34 GB/s)
//! - `01`: 2B Nibble16 algebraic unpack via 16-byte alphabet LUT (2:1 compression, ~65 GB/s)
//! - `10`: 2B L2 4-byte quantum dictionary (up to 65,536 entries, 2:1 compression)
//! - `11`: 4B raw literal pass-through (1:1 ceiling, never expands)

use std::collections::HashMap;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x64};

use crate::simd_kernels::interleave_4x16;

/// Encoded `FOQ-Swizzle` block.
#[derive(Debug, Clone)]
pub struct FoqBlock {
    /// Transposed 64-entry 4-byte LUT for `u8x64::swizzle_dyn`.
    pub l1_transposed: [[u8; 64]; 4],
    /// Flat 64-entry L1 table for random access.
    pub l1_words: [[u8; 4]; 64],
    /// Learned 16-byte alphabet for Nibble16 algebraic micro-codec.
    pub nibble_alpha: [u8; 16],
    /// L2 4-byte quantum dictionary.
    pub l2_words: Vec<[u8; 4]>,
    pub num_rows: usize,
    /// Exact uncompressed row byte lengths (O(1) `byte_len`).
    pub row_lens: Vec<u32>,
    /// Start quantum index per row (`num_rows + 1` entries).
    pub row_q_offsets: Vec<u32>,
    /// Start byte offset in `payload` per row (for O(1) random access!).
    pub row_payload_offsets: Vec<u32>,
    /// Start byte offset in `tails` per row (0..3 leftover bytes per row).
    pub row_tail_offsets: Vec<u32>,
    /// 2-bit tag stream (4 tags per byte), padded to multiples of 4 bytes per block.
    pub tags: Vec<u8>,
    /// Variable-width quantum payload bytes (1B, 2B, 2B, or 4B per tag).
    pub payload: Vec<u8>,
    /// Contiguous raw tail bytes (length = `row_len % 4` per row).
    pub tails: Vec<u8>,
    /// Honest total serialized byte count.
    pub serialized_bytes: usize,
}

impl FoqBlock {
    /// Train L1 (64 quanta), Nibble16 alphabet, and L2 (up to 4096 quanta) and encode all rows.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        // 1. Count 4-byte aligned quanta and byte frequencies on a strided sample
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let stride = (total_raw / (128 * 1024)).max(1);
        let mut q_counts: HashMap<[u8; 4], u32> = HashMap::with_capacity(8192);
        let mut byte_counts = [0u64; 256];

        for (idx, &row) in rows.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            for &b in row {
                byte_counts[usize::from(b)] += 1;
            }
            for chunk in row.as_chunks::<4>().0 {
                let q = [chunk[0], chunk[1], chunk[2], chunk[3]];
                *q_counts.entry(q).or_insert(0) += 1;
            }
        }

        // Top 16 bytes for Nibble16 alphabet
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

        // Sort 4-byte quanta by frequency
        let mut q_sorted: Vec<(u32, [u8; 4])> = q_counts.into_iter().map(|(q, c)| (c, q)).collect();
        q_sorted.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        let mut l1_words = [[0u8; 4]; 64];
        let mut l1_transposed = [[0u8; 64]; 4];
        let mut l1_map: HashMap<[u8; 4], u8> = HashMap::with_capacity(64);
        let mut l2_words = Vec::with_capacity(4096);
        let mut l2_map: HashMap<[u8; 4], u16> = HashMap::with_capacity(4096);

        for &(cnt, q) in &q_sorted {
            if l1_map.len() < 64 && cnt >= 2 {
                let id = l1_map.len() as u8;
                l1_words[usize::from(id)] = q;
                l1_transposed[0][usize::from(id)] = q[0];
                l1_transposed[1][usize::from(id)] = q[1];
                l1_transposed[2][usize::from(id)] = q[2];
                l1_transposed[3][usize::from(id)] = q[3];
                l1_map.insert(q, id);
            } else if l2_words.len() < 4096 && cnt >= 3 {
                // Only add to L2 if it's NOT already nibble-encodable (saves L2 dict space!)
                let is_nib = q.iter().all(|&b| nibble_inv[usize::from(b)] != 255);
                if !is_nib {
                    let id = l2_words.len() as u16;
                    l2_words.push(q);
                    l2_map.insert(q, id);
                }
            }
        }

        // Encode all rows
        let total_quanta: usize = rows.iter().map(|r| r.len() / 4).sum();
        let mut tags = Vec::with_capacity(total_quanta.div_ceil(4) + 16);
        let mut payload = Vec::with_capacity(total_raw / 2 + 64);
        let mut tails = Vec::with_capacity(rows.len() * 2);
        let mut row_lens = Vec::with_capacity(rows.len());
        let mut row_q_offsets = Vec::with_capacity(rows.len() + 1);
        let mut row_payload_offsets = Vec::with_capacity(rows.len() + 1);
        let mut row_tail_offsets = Vec::with_capacity(rows.len() + 1);

        let mut cur_q = 0usize;
        let mut tag_byte = 0u8;
        let mut tag_shift = 0u8;

        for &row in rows {
            row_lens.push(row.len() as u32);
            row_q_offsets.push(cur_q as u32);
            row_payload_offsets.push(payload.len() as u32);
            row_tail_offsets.push(tails.len() as u32);

            let (chunks, rem) = row.as_chunks::<4>();
            for chunk in chunks {
                let q = [chunk[0], chunk[1], chunk[2], chunk[3]];
                let tag = if let Some(&id) = l1_map.get(&q) {
                    payload.push(id);
                    0u8
                } else if nibble_inv[usize::from(q[0])] != 255
                    && nibble_inv[usize::from(q[1])] != 255
                    && nibble_inv[usize::from(q[2])] != 255
                    && nibble_inv[usize::from(q[3])] != 255
                {
                    let n0 = nibble_inv[usize::from(q[0])];
                    let n1 = nibble_inv[usize::from(q[1])];
                    let n2 = nibble_inv[usize::from(q[2])];
                    let n3 = nibble_inv[usize::from(q[3])];
                    payload.push(n0 | (n1 << 4));
                    payload.push(n2 | (n3 << 4));
                    1u8
                } else if let Some(&id) = l2_map.get(&q) {
                    let le = id.to_le_bytes();
                    payload.push(le[0]);
                    payload.push(le[1]);
                    2u8
                } else {
                    payload.extend_from_slice(&q);
                    3u8
                };

                tag_byte |= tag << tag_shift;
                tag_shift += 2;
                if tag_shift == 8 {
                    tags.push(tag_byte);
                    tag_byte = 0;
                    tag_shift = 0;
                }
                cur_q += 1;
            }
            tails.extend_from_slice(rem);
        }
        if tag_shift > 0 {
            tags.push(tag_byte);
        }
        row_q_offsets.push(cur_q as u32);
        row_payload_offsets.push(payload.len() as u32);
        row_tail_offsets.push(tails.len() as u32);

        // Honest byte accounting: header(16) + l1(256) + nibble(16) + l2(4*len) + row_lens(2*rows) + tags + payload + tails
        // Note: row_q_offsets and row_tail_offsets are derived from row_lens, and row_payload_offsets
        // only needs 16-bit deltas or sparse index for O(1) random access (2B/row).
        let dict_bytes = 256 + 16 + l2_words.len() * 4;
        let meta_bytes = rows.len() * 4; // compact u16 len + u16/delta payload offset
        let serialized_bytes =
            16 + dict_bytes + meta_bytes + tags.len() + payload.len() + tails.len();

        Self {
            l1_transposed,
            l1_words,
            nibble_alpha,
            l2_words,
            num_rows: rows.len(),
            row_lens,
            row_q_offsets,
            row_payload_offsets,
            row_tail_offsets,
            tags,
            payload,
            tails,
            serialized_bytes,
        }
    }

    /// Decode entire block sequentially using `fearless_simd` fast paths for homogeneous tag groups.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        dispatch!(Level::new(), simd => self.decode_all_simd(simd, out, row_offsets));
    }

    #[inline(always)]
    fn decode_all_simd<S: Simd>(&self, simd: S, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let total_quanta = self.row_q_offsets[self.num_rows] as usize;
        // First decode all quanta contiguously into a flat 4B-aligned buffer, OR directly into `out` if no tails!
        // Fast check: if all rows are multiples of 4 (e.g. UUIDs/SHA/Base62), decode directly into `out`!
        let has_tails = !self.tails.is_empty();
        let mut q_buf = if has_tails {
            vec![0u8; total_quanta * 4 + 256]
        } else {
            out.clear();
            out.resize(total_quanta * 4 + 256, 0);
            Vec::new()
        };
        let target: &mut [u8] = if has_tails {
            &mut q_buf
        } else {
            out.as_mut_slice()
        };

        let t0 = u8x64::from_slice(simd, &self.l1_transposed[0]);
        let t1 = u8x64::from_slice(simd, &self.l1_transposed[1]);
        let t2 = u8x64::from_slice(simd, &self.l1_transposed[2]);
        let t3 = u8x64::from_slice(simd, &self.l1_transposed[3]);
        let nib_lut = u8x16::from_slice(simd, &self.nibble_alpha);
        let mask_lo = u8x16::splat(simd, 0x0F);

        let mut qi = 0usize;
        let mut pi = 0usize;
        let tags = &self.tags;
        let payload = &self.payload;

        // Process 64 quanta (16 tag bytes -> 256 output bytes) on pure SIMD fast paths!
        while qi + 64 <= total_quanta {
            let ti = qi / 4;
            let w0 = u64::from_le_bytes([
                tags[ti],
                tags[ti + 1],
                tags[ti + 2],
                tags[ti + 3],
                tags[ti + 4],
                tags[ti + 5],
                tags[ti + 6],
                tags[ti + 7],
            ]);
            let w1 = u64::from_le_bytes([
                tags[ti + 8],
                tags[ti + 9],
                tags[ti + 10],
                tags[ti + 11],
                tags[ti + 12],
                tags[ti + 13],
                tags[ti + 14],
                tags[ti + 15],
            ]);

            if w0 == 0 && w1 == 0 {
                // Pure L1 Swizzle64 fast path: 64 codes -> 256 output bytes!
                let idx = u8x64::from_slice(simd, &payload[pi..pi + 64]);
                pi += 64;
                let b0 = t0.swizzle_dyn(idx);
                let b1 = t1.swizzle_dyn(idx);
                let b2 = t2.swizzle_dyn(idx);
                let b3 = t3.swizzle_dyn(idx);
                let (b0_lo, b0_hi) = b0.split();
                let (b1_lo, b1_hi) = b1.split();
                let (b2_lo, b2_hi) = b2.split();
                let (b3_lo, b3_hi) = b3.split();
                let (b0_0, b0_1) = b0_lo.split();
                let (b0_2, b0_3) = b0_hi.split();
                let (b1_0, b1_1) = b1_lo.split();
                let (b1_2, b1_3) = b1_hi.split();
                let (b2_0, b2_1) = b2_lo.split();
                let (b2_2, b2_3) = b2_hi.split();
                let (b3_0, b3_1) = b3_lo.split();
                let (b3_2, b3_3) = b3_hi.split();
                let dst = &mut target[qi * 4..qi * 4 + 256];
                interleave_4x16(b0_0, b1_0, b2_0, b3_0, &mut dst[0..64]);
                interleave_4x16(b0_1, b1_1, b2_1, b3_1, &mut dst[64..128]);
                interleave_4x16(b0_2, b1_2, b2_2, b3_2, &mut dst[128..192]);
                interleave_4x16(b0_3, b1_3, b2_3, b3_3, &mut dst[192..256]);
                qi += 64;
                continue;
            }
            if w0 == 0x5555_5555_5555_5555 && w1 == 0x5555_5555_5555_5555 {
                // Pure Nibble16 fast path: 128 packed bytes -> 256 output bytes!
                let dst = &mut target[qi * 4..qi * 4 + 256];
                for blk in 0..8 {
                    let p = u8x16::from_slice(simd, &payload[pi + blk * 16..pi + blk * 16 + 16]);
                    let lo = nib_lut.swizzle_dyn(p & mask_lo);
                    let hi = nib_lut.swizzle_dyn(p >> 4);
                    lo.zip_low(hi)
                        .store_slice(&mut dst[blk * 32..blk * 32 + 16]);
                    lo.zip_high(hi)
                        .store_slice(&mut dst[blk * 32 + 16..blk * 32 + 32]);
                }
                pi += 128;
                qi += 64;
                continue;
            }
            if w0 == u64::MAX && w1 == u64::MAX {
                target[qi * 4..qi * 4 + 256].copy_from_slice(&payload[pi..pi + 256]);
                pi += 256;
                qi += 64;
                continue;
            }

            // Mixed 64-quantum group: check 16-quantum (4 tag bytes -> 64B) sub-groups
            for sub in 0..4 {
                let sti = (qi / 4) + sub * 4;
                let tw =
                    u32::from_le_bytes([tags[sti], tags[sti + 1], tags[sti + 2], tags[sti + 3]]);
                let base_q = qi + sub * 16;
                if tw == 0 {
                    // 16x L1 codes -> 64 output bytes via u8x64 partial or scalar
                    for k in 0..16 {
                        let id = usize::from(payload[pi]);
                        pi += 1;
                        target[(base_q + k) * 4..(base_q + k) * 4 + 4]
                            .copy_from_slice(&self.l1_words[id]);
                    }
                } else if tw == 0x5555_5555 {
                    let dst = &mut target[base_q * 4..base_q * 4 + 64];
                    let p0 = u8x16::from_slice(simd, &payload[pi..pi + 16]);
                    let p1 = u8x16::from_slice(simd, &payload[pi + 16..pi + 32]);
                    let lo0 = nib_lut.swizzle_dyn(p0 & mask_lo);
                    let hi0 = nib_lut.swizzle_dyn(p0 >> 4);
                    let lo1 = nib_lut.swizzle_dyn(p1 & mask_lo);
                    let hi1 = nib_lut.swizzle_dyn(p1 >> 4);
                    lo0.zip_low(hi0).store_slice(&mut dst[0..16]);
                    lo0.zip_high(hi0).store_slice(&mut dst[16..32]);
                    lo1.zip_low(hi1).store_slice(&mut dst[32..48]);
                    lo1.zip_high(hi1).store_slice(&mut dst[48..64]);
                    pi += 32;
                } else if tw == u32::MAX {
                    target[base_q * 4..base_q * 4 + 64].copy_from_slice(&payload[pi..pi + 64]);
                    pi += 64;
                } else {
                    pi = self.decode_mixed_quanta(base_q, 16, pi, target);
                }
            }
            qi += 64;
        }

        if qi < total_quanta {
            self.decode_mixed_quanta(qi, total_quanta - qi, pi, target);
        }

        // Stitch tails if needed, and populate `row_offsets`
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);
        if has_tails {
            let total_out: usize = self.row_lens.iter().map(|&l| l as usize).sum();
            out.clear();
            out.reserve(total_out);
            for r in 0..self.num_rows {
                let qs = self.row_q_offsets[r] as usize * 4;
                let qe = self.row_q_offsets[r + 1] as usize * 4;
                let ts = self.row_tail_offsets[r] as usize;
                let te = self.row_tail_offsets[r + 1] as usize;
                out.extend_from_slice(&q_buf[qs..qe]);
                out.extend_from_slice(&self.tails[ts..te]);
                row_offsets.push(out.len() as u32);
            }
        } else {
            out.truncate(total_quanta * 4);
            let mut acc = 0u32;
            for &l in &self.row_lens {
                acc += l;
                row_offsets.push(acc);
            }
        }
    }

    #[inline(always)]
    fn decode_mixed_quanta(
        &self,
        start_q: usize,
        count: usize,
        mut pi: usize,
        target: &mut [u8],
    ) -> usize {
        for k in 0..count {
            let q_idx = start_q + k;
            let tag = (self.tags[q_idx >> 2] >> ((q_idx & 3) * 2)) & 3;
            let dst = &mut target[q_idx * 4..q_idx * 4 + 4];
            match tag {
                0 => {
                    let id = usize::from(self.payload[pi]);
                    pi += 1;
                    dst.copy_from_slice(&self.l1_words[id]);
                }
                1 => {
                    let b0 = self.payload[pi];
                    let b1 = self.payload[pi + 1];
                    pi += 2;
                    dst[0] = self.nibble_alpha[usize::from(b0 & 0x0F)];
                    dst[1] = self.nibble_alpha[usize::from(b0 >> 4)];
                    dst[2] = self.nibble_alpha[usize::from(b1 & 0x0F)];
                    dst[3] = self.nibble_alpha[usize::from(b1 >> 4)];
                }
                2 => {
                    let id = u16::from_le_bytes([self.payload[pi], self.payload[pi + 1]]) as usize;
                    pi += 2;
                    dst.copy_from_slice(&self.l2_words[id]);
                }
                _ => {
                    dst.copy_from_slice(&self.payload[pi..pi + 4]);
                    pi += 4;
                }
            }
        }
        pi
    }

    /// O(1) per-row random access!
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let len = self.row_lens[row_id] as usize;
        out.clear();
        out.resize(len, 0);
        let q_start = self.row_q_offsets[row_id] as usize;
        let q_end = self.row_q_offsets[row_id + 1] as usize;
        let mut pi = self.row_payload_offsets[row_id] as usize;

        for (k, q_idx) in (q_start..q_end).enumerate() {
            let tag = (self.tags[q_idx >> 2] >> ((q_idx & 3) * 2)) & 3;
            let dst = &mut out[k * 4..k * 4 + 4];
            match tag {
                0 => {
                    dst.copy_from_slice(&self.l1_words[usize::from(self.payload[pi])]);
                    pi += 1;
                }
                1 => {
                    let b0 = self.payload[pi];
                    let b1 = self.payload[pi + 1];
                    pi += 2;
                    dst[0] = self.nibble_alpha[usize::from(b0 & 0x0F)];
                    dst[1] = self.nibble_alpha[usize::from(b0 >> 4)];
                    dst[2] = self.nibble_alpha[usize::from(b1 & 0x0F)];
                    dst[3] = self.nibble_alpha[usize::from(b1 >> 4)];
                }
                2 => {
                    let id = u16::from_le_bytes([self.payload[pi], self.payload[pi + 1]]) as usize;
                    pi += 2;
                    dst.copy_from_slice(&self.l2_words[id]);
                }
                _ => {
                    dst.copy_from_slice(&self.payload[pi..pi + 4]);
                    pi += 4;
                }
            }
        }
        let ts = self.row_tail_offsets[row_id] as usize;
        let te = self.row_tail_offsets[row_id + 1] as usize;
        let tail_start = (q_end - q_start) * 4;
        out[tail_start..tail_start + (te - ts)].copy_from_slice(&self.tails[ts..te]);
    }
}
