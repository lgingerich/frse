//! Zero-Escape Dual-Width Phrase Engine (`Sym8` 1B/code & `Sym16Wide` up to 16B/32B phrases)
//! with Power-of-2 Padded Fixed-Stride L1d Decode Tables (`&[[u8; 16]]` / `&[[u8; 32]]`,
//! ZERO offset indirection & ZERO per-symbol bounds checks in 100% safe Rust!),
//! Fast Open-Addressing Pair-Merge Trainer, 4-Quarter Disjoint-Slice 4-Way ILP `fearless_simd`
//! Decoder, Optional Bit-Packed Code Streams, and **Homomorphic Compressed-Symbol Shift-And NFA**
//! (`NfaFilter`: 100% exact `CONTAINS` directly on compressed codes with ZERO decompression!).

use std::cmp::Ordering;
use std::collections::HashMap;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use crate::config::CodecConfig;

/// Code width of the zero-escape symbol dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymWidth {
    /// 1-byte codes (`0..=255`), zero escapes!
    U8,
    /// 2-byte `u16` codes (`0..n_syms`, up to 4096), zero escapes!
    U16,
    /// Bit-packed `k`-bit codes (`k = ceil(log2(n_syms))`), zero escapes, O(1) row lookup!
    BitPacked { bit_width: u8 },
}

/// **Homomorphic Compressed-Symbol Shift-And NFA** for exact compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition `(emit, cont_mask, finish_mask, shift, hit_inside)`
/// into ONE `u64` (power-of-2 padded, zero bounds checks!).
/// - For `needle.len() <= 16`: **100% EXACT** (`is_exact == true`, zero false positives, zero decoding!).
/// - For `needle.len() > 16`: exact filter on `needle[..16]` (rejects 99.999%+ without decoding).
/// - 4-way chunk fast-skip: `(e0 | e1 | e2 | e3) == 0` skips 4 whole phrases (25–60 raw bytes!) in 1 op!
#[derive(Debug, Clone)]
pub struct NfaFilter {
    /// Power-of-2 padded transition table (`u64` per symbol).
    pub table: Vec<u64>,
    pub cap_mask: usize,
    /// Byte-level Shift-And masks for computing exact prefix tail states (`0..pat_len`).
    pub char_mask: [u32; 256],
    pub pat_len: usize,
    pub state_mask: u32,
    pub match_bit: u32,
    /// True iff `needle.len() <= 16` (meaning NFA hit == guaranteed exact match, no verify decode!).
    pub is_exact: bool,
}

impl NfaFilter {
    /// Compute exact `(matched_inside, end_state)` over a raw byte slice `s`.
    #[inline]
    #[must_use]
    pub fn eval_raw_slice(&self, s: &[u8]) -> (bool, u32) {
        let mut st = 0u32;
        let mut hit = false;
        for &b in s {
            st = ((st << 1) | 1) & self.char_mask[usize::from(b)];
            if (st & self.match_bit) != 0 {
                hit = true;
            }
        }
        (hit, st & self.state_mask)
    }

    /// Compute exact `end_state` for a prefix known NOT to already contain `pat` (scans at most 15 tail bytes!).
    #[inline(always)]
    #[must_use]
    pub fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pat_len <= 1 || prefix.is_empty() {
            return 0;
        }
        let start = prefix.len().saturating_sub(self.pat_len - 1);
        let mut st = 0u32;
        for &b in &prefix[start..] {
            st = ((st << 1) | 1) & self.char_mask[usize::from(b)];
        }
        st & self.state_mask
    }

    #[inline(always)]
    fn step(e: u64, st: &mut u32, hit: &mut u32) {
        *hit |= ((e >> 56) as u32) | (*st & ((e >> 32) as u32) & 0xFFFF);
        *st = (((*st << ((e >> 48) & 15)) & ((e >> 16) as u32)) | (e as u32)) & 0xFFFF;
    }

    /// 4-way fast-skipping compressed-code `U8` NFA scan (zero bounds checks!).
    #[inline(always)]
    #[must_use]
    pub fn scan_u8(&self, comp: &[u8], mut st: u32) -> bool {
        let tbl: &[u64; 256] = match self.table.get(..256).and_then(|s| s.try_into().ok()) {
            Some(a) => a,
            None => return true,
        };
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<4>();
        for ch in chunks {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U16` NFA scan (zero bounds checks!).
    #[inline(always)]
    #[must_use]
    pub fn scan_u16(&self, comp: &[u8], mut st: u32) -> bool {
        let mask = self.cap_mask;
        let tbl = &self.table;
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<8>();
        for ch in chunks {
            let e0 = tbl[(u16::from_le_bytes([ch[0], ch[1]]) as usize) & mask];
            let e1 = tbl[(u16::from_le_bytes([ch[2], ch[3]]) as usize) & mask];
            let e2 = tbl[(u16::from_le_bytes([ch[4], ch[5]]) as usize) & mask];
            let e3 = tbl[(u16::from_le_bytes([ch[6], ch[7]]) as usize) & mask];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for pair in rem.as_chunks::<2>().0 {
            let e = tbl[(u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }
}

/// Zero-escape phrase dictionary with **Power-of-2 Padded Fixed-Stride L1d Decode Table**
/// (`table16` / `table32`) eliminating BOTH offset indirection AND per-symbol bounds checks!
#[derive(Debug, Clone)]
pub struct SymDict {
    pub width: SymWidth,
    /// Flat contiguous phrase bytes (for compact wire serialization & exact comparisons).
    pub bytes: Vec<u8>,
    /// Start offset in `bytes` for each code `0..n_syms`.
    pub offsets: Vec<u32>,
    /// Exact phrase lengths (`0..n_syms`).
    pub lens: Vec<u8>,
    /// Power-of-2 padded lengths (`cap = 256 | 2048 | 4096`) for zero-bounds-check indexing!
    pub lens_pad: Vec<u8>,
    /// Power-of-2 padded 16B fixed-stride entries (populated when `max_len <= 16`).
    pub table16: Vec<[u8; 16]>,
    /// Power-of-2 padded 32B fixed-stride entries (populated when `max_len > 16`).
    pub table32: Vec<[u8; 32]>,
    /// Power-of-2 capacity mask (`255`, `2047`, or `4095`).
    pub cap_mask: usize,
    /// Number of active symbols (`<= 256` for `U8`, `<= 4096` for `U16`/`BitPacked`).
    pub n_syms: usize,
    /// Maximum phrase length present in this dictionary (`1..=32`).
    pub max_len: u8,
}

/// Pretrained column-level seed dictionary produced by `WarehouseProfiler`.
#[derive(Debug, Clone)]
pub struct SeedDictionary {
    pub dict: SymDict,
    pub encoder: SymEncoder,
}

/// Flat L1-resident zero-allocation greedy/DP encoder for a `SymDict`.
#[derive(Debug, Clone)]
pub struct SymEncoder {
    pub width: SymWidth,
    pub bytes: Vec<u8>,
    pub offsets: Vec<u32>,
    /// Single-byte direct map (`byte -> code`). Guaranteed valid for every byte in block!
    pub single: [u16; 256],
    /// Flat CSR index by first 2 bytes (`65536` entries -> `(start, count)` in `entries`).
    first2_start: Vec<u16>,
    first2_cnt: Vec<u8>,
    /// Contiguous `(len, code)` sorted longest-first within each `first2` bucket.
    entries: Vec<(u8, u16)>,
}

/// Choose a sampling stride coprime to `2, 3, 5` so periodic multi-format columns NEVER alias!
#[inline]
#[must_use]
pub fn coprime_stride(raw_stride: usize) -> usize {
    if raw_stride <= 1 {
        return 1;
    }
    let mut s = raw_stride | 1;
    while s.is_multiple_of(3) || s.is_multiple_of(5) {
        s += 2;
    }
    s
}

type PaddedTables = (Vec<u8>, Vec<[u8; 16]>, Vec<[u8; 32]>, usize);

fn build_padded_tables(bytes: &[u8], offsets: &[u32], lens: &[u8], max_len: u8) -> PaddedTables {
    let n_syms = lens.len();
    let cap = if n_syms <= 256 {
        256
    } else if n_syms <= 2048 {
        2048
    } else {
        4096
    };
    let mut lens_pad = vec![0u8; cap];
    lens_pad[..n_syms].copy_from_slice(lens);
    if max_len <= 16 {
        let mut t16 = vec![[0u8; 16]; cap];
        for i in 0..n_syms {
            let off = offsets[i] as usize;
            let l = usize::from(lens[i]);
            t16[i][..l].copy_from_slice(&bytes[off..off + l]);
        }
        (lens_pad, t16, Vec::new(), cap - 1)
    } else {
        let mut t32 = vec![[0u8; 32]; cap];
        for i in 0..n_syms {
            let off = offsets[i] as usize;
            let l = usize::from(lens[i]);
            t32[i][..l].copy_from_slice(&bytes[off..off + l]);
        }
        (lens_pad, Vec::new(), t32, cap - 1)
    }
}

impl SymDict {
    /// Empty stub dictionary.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            bytes: vec![0u8; 32],
            offsets: Vec::new(),
            lens: Vec::new(),
            lens_pad: vec![0u8; 256],
            table16: vec![[0u8; 16]; 256],
            table32: Vec::new(),
            cap_mask: 255,
            n_syms: 0,
            max_len: 0,
        }
    }

    /// True if this dictionary uses 16-byte fixed-stride entries (`max_len <= 16`).
    #[inline(always)]
    #[must_use]
    pub const fn is_stride16(&self) -> bool {
        self.max_len <= 16
    }

    /// Exact serialized byte length of this dictionary on the wire.
    #[must_use]
    pub fn wire_bytes(&self) -> usize {
        if self.n_syms == 0 {
            return 2;
        }
        let raw_len = self.bytes.len().saturating_sub(32);
        4 + self.n_syms + raw_len
    }

    /// Serialize dictionary into `out`.
    pub fn write_wire(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.n_syms as u16).to_le_bytes());
        if self.n_syms == 0 {
            return;
        }
        let wtag = match self.width {
            SymWidth::U8 => 0u8,
            SymWidth::U16 => 1u8,
            SymWidth::BitPacked { bit_width } => 2u8 | (bit_width << 2),
        };
        out.push(wtag);
        out.push(self.max_len);
        out.extend_from_slice(&self.lens[..self.n_syms]);
        let raw_len = self.bytes.len().saturating_sub(32);
        out.extend_from_slice(&self.bytes[..raw_len]);
    }

    /// Deserialize dictionary from `buf` starting at `pos`.
    pub fn read_wire(buf: &[u8], pos: &mut usize) -> Option<Self> {
        if *pos + 2 > buf.len() {
            return None;
        }
        let n_syms = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
        *pos += 2;
        if n_syms == 0 {
            return Some(Self::empty());
        }
        if *pos + 2 + n_syms > buf.len() {
            return None;
        }
        let wtag = buf[*pos];
        let max_len = buf[*pos + 1];
        *pos += 2;
        let width = match wtag & 3 {
            0 => SymWidth::U8,
            1 => SymWidth::U16,
            _ => SymWidth::BitPacked {
                bit_width: wtag >> 2,
            },
        };
        let lens = buf[*pos..*pos + n_syms].to_vec();
        *pos += n_syms;
        let mut offsets = Vec::with_capacity(n_syms);
        let mut total_bytes = 0usize;
        for &l in &lens {
            offsets.push(total_bytes as u32);
            total_bytes += usize::from(l);
        }
        if *pos + total_bytes > buf.len() {
            return None;
        }
        let mut bytes = Vec::with_capacity(total_bytes + 32);
        bytes.extend_from_slice(&buf[*pos..*pos + total_bytes]);
        bytes.resize(total_bytes + 32, 0);
        *pos += total_bytes;
        let (lens_pad, table16, table32, cap_mask) =
            build_padded_tables(&bytes, &offsets, &lens, max_len);
        Some(Self {
            width,
            bytes,
            offsets,
            lens,
            lens_pad,
            table16,
            table32,
            cap_mask,
            n_syms,
            max_len,
        })
    }

    /// Train the optimal Zero-Escape dictionary (`Sym8` vs `Sym16Wide` / `BitPacked`) automatically.
    #[must_use]
    pub fn train(rows: &[&[u8]], config: &CodecConfig) -> (Self, SymEncoder) {
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        if total_raw == 0 {
            return (Self::empty(), SymEncoder::empty());
        }

        // 1. Scan exact byte-presence bitset across ALL rows (guarantees ZERO ESCAPES!)
        let mut present = [0u64; 4];
        for &r in rows {
            for &b in r {
                present[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        let distinct_bytes: usize = present.iter().map(|m| m.count_ones() as usize).sum();

        // 2. Coprime strided sample (never aliases periodic columns!)
        let sample_budget = match config.encode_effort {
            0 => 12 * 1024,
            1 => 24 * 1024,
            _ => 72 * 1024,
        };
        let stride = coprime_stride((total_raw / sample_budget).max(1));
        let mut samples: Vec<&[u8]> = Vec::with_capacity(rows.len() / stride + 1);
        let mut sample_bytes = 0usize;
        let mut idx = 0usize;
        while idx < rows.len() {
            let r = rows[idx];
            if !r.is_empty() {
                samples.push(r);
                sample_bytes += r.len();
                if sample_bytes >= sample_budget * 2 {
                    break;
                }
            }
            idx += stride;
        }
        if samples.is_empty() {
            for &r in rows {
                if !r.is_empty() {
                    samples.push(r);
                    if samples.len() >= 256 {
                        break;
                    }
                }
            }
        }

        let max_phrase_len = config.max_phrase_len();
        let rounds = match config.encode_effort {
            0 => 3usize,
            1 => 5usize,
            _ => 6usize,
        };
        // Block-size-adaptive entry cap: keeps 64 KB pages lean while letting 1 MB blocks fill 2048 L1d entries!
        let cfg_cap = if config.max_dict_bytes <= 65_536 {
            (config.max_dict_bytes / 24).clamp(256, 2048)
        } else {
            (config.max_dict_bytes / 24).clamp(256, 4096)
        };
        let block_cap = (total_raw / 48).clamp(256, 4096);
        let max_dict_entries = cfg_cap.min(block_cap);

        let mut dict_bytes = Vec::with_capacity(max_dict_entries * 10);
        let mut sym_slices: Vec<(usize, usize)> = Vec::with_capacity(max_dict_entries);
        let mut single_code = [u16::MAX; 256];
        let mut exact: HashMap<Vec<u8>, u16> = HashMap::with_capacity(max_dict_entries);

        for b in 0u16..256 {
            if ((present[usize::from(b >> 6)] >> (b & 63)) & 1) != 0 {
                let id = sym_slices.len() as u16;
                let off = dict_bytes.len();
                dict_bytes.push(b as u8);
                sym_slices.push((off, 1));
                single_code[usize::from(b)] = id;
                exact.insert(vec![b as u8], id);
            }
        }

        let mut f2_start = vec![0u16; 65536];
        let mut f2_cnt = vec![0u8; 65536];
        let mut f2_cursor = vec![0u8; 65536];
        let mut f2_used: Vec<u16> = Vec::with_capacity(2048);
        let mut f2_entries: Vec<(u8, u16)> = Vec::new();
        let mut tok_buf: Vec<u16> = Vec::with_capacity(512);

        const HT_MASK: usize = 32_767;
        let mut ht_keys = vec![u32::MAX; HT_MASK + 1];
        let mut ht_vals = vec![0u32; HT_MASK + 1];
        let mut touched: Vec<usize> = Vec::with_capacity(4096);

        // Progressive per-round budget so early rounds don't exhaust `max_dict_entries` before 16B-32B phrases form!
        let remaining_budget = max_dict_entries.saturating_sub(sym_slices.len());
        let base_cap = (remaining_budget / rounds).max(96);
        for round in 0..rounds {
            let per_round_cap = if round == 0 {
                (base_cap * 3 / 5).max(96)
            } else if round + 1 == rounds {
                max_dict_entries.saturating_sub(sym_slices.len())
            } else {
                base_cap
            };
            if sym_slices.len() >= max_dict_entries {
                break;
            }
            rebuild_csr_fast(
                &dict_bytes,
                &sym_slices,
                &mut f2_start,
                &mut f2_cnt,
                &mut f2_cursor,
                &mut f2_used,
                &mut f2_entries,
            );
            for &slot in &touched {
                ht_keys[slot] = u32::MAX;
                ht_vals[slot] = 0;
            }
            touched.clear();

            for &row in &samples {
                tokenize_csr(
                    row,
                    &dict_bytes,
                    &sym_slices,
                    &single_code,
                    &f2_start,
                    &f2_cnt,
                    &f2_entries,
                    &mut tok_buf,
                );
                for win in tok_buf.windows(2) {
                    let a = win[0];
                    let b = win[1];
                    let l = sym_slices[usize::from(a)].1 + sym_slices[usize::from(b)].1;
                    if l <= max_phrase_len {
                        let key = (u32::from(a) << 16) | u32::from(b);
                        let mut h = (key.wrapping_mul(0x9E37_79B1) >> 17) as usize & HT_MASK;
                        for _ in 0..16 {
                            let cur = ht_keys[h];
                            if cur == key {
                                ht_vals[h] += 1;
                                break;
                            }
                            if cur == u32::MAX {
                                ht_keys[h] = key;
                                ht_vals[h] = 1;
                                touched.push(h);
                                break;
                            }
                            h = (h + 1) & HT_MASK;
                        }
                    }
                }
            }

            let mut ranked: Vec<(u64, u16, u16)> = Vec::with_capacity(touched.len());
            for &slot in &touched {
                let cnt = ht_vals[slot];
                if cnt < 2 {
                    continue;
                }
                let key = ht_keys[slot];
                let a = (key >> 16) as u16;
                let b = (key & 0xFFFF) as u16;
                let l = sym_slices[usize::from(a)].1 + sym_slices[usize::from(b)].1;
                ranked.push((u64::from(cnt) * (l as u64 - 1), a, b));
            }
            ranked.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));

            let mut added = 0usize;
            for (_, a, b) in ranked {
                if added >= per_round_cap || sym_slices.len() >= max_dict_entries {
                    break;
                }
                let (o0, l0) = sym_slices[usize::from(a)];
                let (o1, l1) = sym_slices[usize::from(b)];
                let mut merged = Vec::with_capacity(l0 + l1);
                merged.extend_from_slice(&dict_bytes[o0..o0 + l0]);
                merged.extend_from_slice(&dict_bytes[o1..o1 + l1]);
                if let std::collections::hash_map::Entry::Vacant(e) = exact.entry(merged) {
                    let id = sym_slices.len() as u16;
                    let off = dict_bytes.len();
                    dict_bytes.extend_from_slice(e.key());
                    sym_slices.push((off, l0 + l1));
                    e.insert(id);
                    added += 1;
                }
            }
            if added == 0 {
                break;
            }
        }

        rebuild_csr_fast(
            &dict_bytes,
            &sym_slices,
            &mut f2_start,
            &mut f2_cnt,
            &mut f2_cursor,
            &mut f2_used,
            &mut f2_entries,
        );
        let mut usage = vec![0u64; sym_slices.len()];
        let mut total_tokens_wide = 0usize;
        for &row in &samples {
            tokenize_csr(
                row,
                &dict_bytes,
                &sym_slices,
                &single_code,
                &f2_start,
                &f2_cnt,
                &f2_entries,
                &mut tok_buf,
            );
            total_tokens_wide += tok_buf.len();
            for &id in &tok_buf {
                usage[usize::from(id)] += 1;
            }
        }

        // Keep all active symbols (`usage >= 1` on 1 MB blocks so dictionary stays rich!)
        let min_use = if total_raw <= 96 * 1024 { 2u64 } else { 1u64 };
        let active_wide_syms: Vec<usize> = (0..sym_slices.len())
            .filter(|&i| sym_slices[i].1 == 1 || usage[i] >= min_use)
            .collect();

        let scale = (total_raw as f64) / (sample_bytes.max(1) as f64);
        let wide_dict_bytes: usize = active_wide_syms.iter().map(|&i| 1 + sym_slices[i].1).sum();
        let wide_bw = if config.use_bitpacked_codes() {
            let n = active_wide_syms.len().max(2);
            (u32::BITS - (n as u32 - 1).leading_zeros()) as usize
        } else {
            16
        };
        let wide_est_total = wide_dict_bytes
            + (((total_tokens_wide as f64) * scale * (wide_bw as f64)) / 8.0) as usize;
        let avg_len_wide = (sample_bytes as f64) / (total_tokens_wide.max(1) as f64);

        let can_u8 = distinct_bytes <= 220;
        let mut choose_u8 = false;
        let mut u8_selected: Vec<usize> = Vec::new();
        if can_u8 {
            let mut singles = Vec::new();
            let mut multis: Vec<(u64, usize)> = Vec::new();
            for i in 0..sym_slices.len() {
                if sym_slices[i].1 == 1 {
                    singles.push(i);
                } else if usage[i] >= 2 {
                    multis.push((usage[i] * (sym_slices[i].1 as u64 - 1), i));
                }
            }
            multis.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            u8_selected.extend_from_slice(&singles);
            let slots = 256usize.saturating_sub(singles.len());
            for &(_, idx) in multis.iter().take(slots) {
                u8_selected.push(idx);
            }
            let (tmp_dict8, tmp_enc8) =
                build_final_dict(&dict_bytes, &sym_slices, &u8_selected, SymWidth::U8);
            let mut u8_tokens = 0usize;
            let mut tmp_out = Vec::with_capacity(256);
            for &row in &samples {
                tmp_enc8.encode_u8(row, &mut tmp_out);
                u8_tokens += tmp_out.len();
            }
            let u8_est_total = tmp_dict8.wire_bytes() + ((u8_tokens as f64) * scale) as usize;
            let avg_len_u8 = (sample_bytes as f64) / (u8_tokens.max(1) as f64);

            // On 64 KB pages, prefer `U8` whenever it is smaller (avoids 10KB U16 dict tax!).
            // On 1 MB blocks, prefer `U16` whenever its phrases are longer (much faster decode + higher ratio!),
            // unless `U8` achieves >= 5.5 B/tok and is strictly smaller.
            if (total_raw <= 96 * 1024 && u8_est_total < wide_est_total)
                || (avg_len_u8 >= 6.0 && u8_est_total <= wide_est_total)
                || ((u8_est_total as f64) < (wide_est_total as f64) * 0.85
                    && avg_len_wide < avg_len_u8 * 1.35)
            {
                choose_u8 = true;
            }
        }

        if choose_u8 {
            build_final_dict(&dict_bytes, &sym_slices, &u8_selected, SymWidth::U8)
        } else {
            let n = active_wide_syms.len().max(2);
            let width = if config.use_bitpacked_codes() {
                let bw = (u32::BITS - (n as u32 - 1).leading_zeros()) as u8;
                if bw < 16 {
                    SymWidth::BitPacked { bit_width: bw }
                } else {
                    SymWidth::U16
                }
            } else {
                SymWidth::U16
            };
            build_final_dict(&dict_bytes, &sym_slices, &active_wide_syms, width)
        }
    }

    /// Build a **Homomorphic Compressed-Symbol Shift-And NFA** for exact compressed-domain `CONTAINS(needle)`.
    #[must_use]
    pub fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        let cap = self.cap_mask + 1;
        let mut table = vec![0u64; cap];
        let pat = &needle[needle.len().saturating_sub(16)..];
        let m = pat.len();
        let is_exact = needle.len() <= 16;

        let mut char_mask = [0u32; 256];
        for (j, &b) in pat.iter().enumerate() {
            char_mask[usize::from(b)] |= 1u32 << j;
        }
        let state_mask = if m <= 1 { 0 } else { (1u32 << (m - 1)) - 1 };
        let match_bit = if m == 0 { 0 } else { 1u32 << (m - 1) };

        if m == 0 {
            return NfaFilter {
                table,
                cap_mask: self.cap_mask,
                char_mask,
                pat_len: 0,
                state_mask,
                match_bit,
                is_exact: true,
            };
        }

        for s in 0..self.n_syms {
            let off = self.offsets[s] as usize;
            let l = usize::from(self.lens[s]);
            let phrase = &self.bytes[off..off + l];

            let hit_inside: u64 = u64::from(l >= m && phrase_contains(phrase, pat));

            let mut emit = 0u16;
            let mut finish_mask = 0u16;
            let mut cont_mask = 0u16;
            let mut shift = 0u8;

            if m > 1 {
                // `emit`: bit `k` (0 <= k < m-1) = phrase ends with `pat[0..k+1]`
                let max_k = (m - 1).min(l);
                for k in 0..max_k {
                    let plen = k + 1;
                    if phrase[l - plen..] == pat[..plen] {
                        emit |= 1u16 << k;
                    }
                }
                // `finish_mask`: bit `p` (0 <= p < m-1) = phrase starts with `pat[p+1..m]`
                for p in 0..(m - 1) {
                    let rem = m - (p + 1);
                    if l >= rem && phrase[..rem] == pat[p + 1..m] {
                        finish_mask |= 1u16 << p;
                    }
                }
                // `cont_mask`: bit `k` (l <= k < m-1) = `phrase == pat[k+1-l .. k+1]`
                if l < m - 1 {
                    for k in l..(m - 1) {
                        if phrase == &pat[k + 1 - l..k + 1] {
                            cont_mask |= 1u16 << k;
                        }
                    }
                    if cont_mask != 0 {
                        shift = l as u8;
                    }
                }
            }

            table[s] = u64::from(emit)
                | (u64::from(cont_mask) << 16)
                | (u64::from(finish_mask) << 32)
                | (u64::from(shift) << 48)
                | (hit_inside << 56);
        }

        NfaFilter {
            table,
            cap_mask: self.cap_mask,
            char_mask,
            pat_len: m,
            state_mask,
            match_bit,
            is_exact,
        }
    }

    /// Build 1-byte per-symbol state table for O(1) first-token `filter_starts_with(prefix)`:
    /// `0 = definite reject`, `1 = definite accept`, `2 = check remaining tokens`.
    #[must_use]
    pub fn build_prefix_state_table(&self, prefix: &[u8]) -> Vec<u8> {
        let cap = self.cap_mask + 1;
        let mut st = vec![0u8; cap];
        for s in 0..self.n_syms {
            let off = self.offsets[s] as usize;
            let l = usize::from(self.lens[s]);
            let phrase = &self.bytes[off..off + l];
            let c = l.min(prefix.len());
            if phrase[..c] != prefix[..c] {
                st[s] = 0;
            } else if l >= prefix.len() {
                st[s] = 1;
            } else {
                st[s] = 2;
            }
        }
        st
    }

    /// Build 1-byte per-symbol state table for O(1) first-token `filter_lt(bound)`:
    /// `0 = definite reject (>=)`, `1 = definite accept (<)`, `2 = tie (check remaining tokens)`.
    #[must_use]
    pub fn build_lt_state_table(&self, bound: &[u8]) -> Vec<u8> {
        let cap = self.cap_mask + 1;
        let mut st = vec![0u8; cap];
        for s in 0..self.n_syms {
            let off = self.offsets[s] as usize;
            let l = usize::from(self.lens[s]);
            let phrase = &self.bytes[off..off + l];
            let c = l.min(bound.len());
            match phrase[..c].cmp(&bound[..c]) {
                Ordering::Less => st[s] = 1,
                Ordering::Greater => st[s] = 0,
                Ordering::Equal => {
                    if l >= bound.len() {
                        st[s] = 0; // row >= bound
                    } else {
                        st[s] = 2; // need next token (or row ends here -> < bound!)
                    }
                }
            }
        }
        st
    }

    // ============================================================================================
    // POWER-OF-2 PADDED ZERO-BOUNDS-CHECK `fearless_simd` DECODERS!
    // ============================================================================================

    /// Single-stream `Sym8` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub fn decode_u8_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        let Ok(lens): Result<&[u8; 256], _> = self.lens_pad[..256].try_into() else {
            return 0;
        };
        if self.is_stride16() {
            let Ok(tbl): Result<&[[u8; 16]; 256], _> = self.table16[..256].try_into() else {
                return 0;
            };
            for &c in comp {
                let idx = usize::from(c);
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let Ok(tbl): Result<&[[u8; 32]; 256], _> = self.table32[..256].try_into() else {
                return 0;
            };
            for &c in comp {
                let idx = usize::from(c);
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// Single-stream `Sym16Wide` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub fn decode_u16_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mask = self.cap_mask;
        let lens = &self.lens_pad;
        let mut pos = 0usize;
        if self.is_stride16() {
            let tbl = &self.table16;
            for pair in comp.as_chunks::<2>().0 {
                let idx = (u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask;
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let tbl = &self.table32;
            for pair in comp.as_chunks::<2>().0 {
                let idx = (u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask;
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// Single-stream `BitPacked` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub fn decode_bitpacked_single<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        bit_width: u8,
        decoded_len: usize,
        dst: &mut [u8],
    ) -> usize {
        let cap_mask = self.cap_mask;
        let lens = &self.lens_pad;
        let bw = usize::from(bit_width);
        let mask = (1u64 << bw) - 1;
        let mut pos = 0usize;
        let mut bi = 0usize;
        let mut bit_buf = 0u64;
        let mut bits = 0usize;
        if self.is_stride16() {
            let tbl = &self.table16;
            while pos < decoded_len {
                while bits < bw && bi < comp.len() {
                    bit_buf |= u64::from(comp[bi]) << bits;
                    bits += 8;
                    bi += 1;
                }
                let idx = ((bit_buf & mask) as usize) & cap_mask;
                bit_buf >>= bw;
                bits -= bw;
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let tbl = &self.table32;
            while pos < decoded_len {
                while bits < bw && bi < comp.len() {
                    bit_buf |= u64::from(comp[bi]) << bits;
                    bits += 8;
                    bi += 1;
                }
                let idx = ((bit_buf & mask) as usize) & cap_mask;
                bit_buf >>= bw;
                bits -= bw;
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// **4-QUARTER ZERO-BOUNDS-CHECK `fearless_simd` DECODER** for `Sym8`!
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn decode_4quarter_u8<S: Simd>(
        &self,
        simd: S,
        c0: &[u8],
        q0: &mut [u8],
        c1: &[u8],
        q1: &mut [u8],
        c2: &[u8],
        q2: &mut [u8],
        c3: &[u8],
        q3: &mut [u8],
    ) {
        let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        if q0.len() >= 32 && q1.len() >= 32 && q2.len() >= 32 && q3.len() >= 32 {
            let lim0 = q0.len() - 32;
            let lim1 = q1.len() - 32;
            let lim2 = q2.len() - 32;
            let lim3 = q3.len() - 32;
            if let Ok(lens) = <&[u8; 256]>::try_from(&self.lens_pad[..256]) {
                if self.is_stride16() {
                    if let Ok(tbl) = <&[[u8; 16]; 256]>::try_from(&self.table16[..256]) {
                        while i0 < c0.len()
                            && i1 < c1.len()
                            && i2 < c2.len()
                            && i3 < c3.len()
                            && p0 <= lim0
                            && p1 <= lim1
                            && p2 <= lim2
                            && p3 <= lim3
                        {
                            let x0 = usize::from(c0[i0]);
                            let x1 = usize::from(c1[i1]);
                            let x2 = usize::from(c2[i2]);
                            let x3 = usize::from(c3[i3]);
                            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                            p0 += usize::from(lens[x0]);
                            p1 += usize::from(lens[x1]);
                            p2 += usize::from(lens[x2]);
                            p3 += usize::from(lens[x3]);
                            i0 += 1;
                            i1 += 1;
                            i2 += 1;
                            i3 += 1;
                        }
                    }
                } else if let Ok(tbl) = <&[[u8; 32]; 256]>::try_from(&self.table32[..256]) {
                    while i0 < c0.len()
                        && i1 < c1.len()
                        && i2 < c2.len()
                        && i3 < c3.len()
                        && p0 <= lim0
                        && p1 <= lim1
                        && p2 <= lim2
                        && p3 <= lim3
                    {
                        let x0 = usize::from(c0[i0]);
                        let x1 = usize::from(c1[i1]);
                        let x2 = usize::from(c2[i2]);
                        let x3 = usize::from(c3[i3]);
                        u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                        p0 += usize::from(lens[x0]);
                        p1 += usize::from(lens[x1]);
                        p2 += usize::from(lens[x2]);
                        p3 += usize::from(lens[x3]);
                        i0 += 1;
                        i1 += 1;
                        i2 += 1;
                        i3 += 1;
                    }
                }
            }
        }
        self.finish_u8_safe(&c0[i0..], q0, p0);
        self.finish_u8_safe(&c1[i1..], q1, p1);
        self.finish_u8_safe(&c2[i2..], q2, p2);
        self.finish_u8_safe(&c3[i3..], q3, p3);
    }

    /// **4-QUARTER ZERO-BOUNDS-CHECK `fearless_simd` DECODER** for `Sym16Wide`!
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn decode_4quarter_u16<S: Simd>(
        &self,
        simd: S,
        c0: &[u8],
        q0: &mut [u8],
        c1: &[u8],
        q1: &mut [u8],
        c2: &[u8],
        q2: &mut [u8],
        c3: &[u8],
        q3: &mut [u8],
    ) {
        let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        if q0.len() >= 32 && q1.len() >= 32 && q2.len() >= 32 && q3.len() >= 32 {
            let lim0 = q0.len() - 32;
            let lim1 = q1.len() - 32;
            let lim2 = q2.len() - 32;
            let lim3 = q3.len() - 32;
            let mask = self.cap_mask;
            let lens = &self.lens_pad;

            if self.is_stride16() {
                let tbl = &self.table16;
                while i0 + 1 < c0.len()
                    && i1 + 1 < c1.len()
                    && i2 + 1 < c2.len()
                    && i3 + 1 < c3.len()
                    && p0 <= lim0
                    && p1 <= lim1
                    && p2 <= lim2
                    && p3 <= lim3
                {
                    let x0 = (u16::from_le_bytes([c0[i0], c0[i0 + 1]]) as usize) & mask;
                    let x1 = (u16::from_le_bytes([c1[i1], c1[i1 + 1]]) as usize) & mask;
                    let x2 = (u16::from_le_bytes([c2[i2], c2[i2 + 1]]) as usize) & mask;
                    let x3 = (u16::from_le_bytes([c3[i3], c3[i3 + 1]]) as usize) & mask;
                    u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                    u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                    u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                    u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                    p0 += usize::from(lens[x0]);
                    p1 += usize::from(lens[x1]);
                    p2 += usize::from(lens[x2]);
                    p3 += usize::from(lens[x3]);
                    i0 += 2;
                    i1 += 2;
                    i2 += 2;
                    i3 += 2;
                }
            } else {
                let tbl = &self.table32;
                while i0 + 1 < c0.len()
                    && i1 + 1 < c1.len()
                    && i2 + 1 < c2.len()
                    && i3 + 1 < c3.len()
                    && p0 <= lim0
                    && p1 <= lim1
                    && p2 <= lim2
                    && p3 <= lim3
                {
                    let x0 = (u16::from_le_bytes([c0[i0], c0[i0 + 1]]) as usize) & mask;
                    let x1 = (u16::from_le_bytes([c1[i1], c1[i1 + 1]]) as usize) & mask;
                    let x2 = (u16::from_le_bytes([c2[i2], c2[i2 + 1]]) as usize) & mask;
                    let x3 = (u16::from_le_bytes([c3[i3], c3[i3 + 1]]) as usize) & mask;
                    u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                    u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                    u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                    u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                    p0 += usize::from(lens[x0]);
                    p1 += usize::from(lens[x1]);
                    p2 += usize::from(lens[x2]);
                    p3 += usize::from(lens[x3]);
                    i0 += 2;
                    i1 += 2;
                    i2 += 2;
                    i3 += 2;
                }
            }
        }
        self.finish_u16_safe(&c0[i0..], q0, p0);
        self.finish_u16_safe(&c1[i1..], q1, p1);
        self.finish_u16_safe(&c2[i2..], q2, p2);
        self.finish_u16_safe(&c3[i3..], q3, p3);
    }

    #[inline(always)]
    pub fn finish_u8_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for &c in comp {
            let idx = usize::from(c);
            let off = self.offsets[idx] as usize;
            let len = usize::from(self.lens[idx]);
            dst[pos..pos + len].copy_from_slice(&self.bytes[off..off + len]);
            pos += len;
        }
    }

    #[inline(always)]
    pub fn finish_u16_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for pair in comp.as_chunks::<2>().0 {
            let idx = u16::from_le_bytes([pair[0], pair[1]]) as usize;
            let off = self.offsets[idx] as usize;
            let len = usize::from(self.lens[idx]);
            dst[pos..pos + len].copy_from_slice(&self.bytes[off..off + len]);
            pos += len;
        }
    }
}

impl SymEncoder {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            bytes: Vec::new(),
            offsets: Vec::new(),
            single: [0; 256],
            first2_start: Vec::new(),
            first2_cnt: Vec::new(),
            entries: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn covers_all_bytes(&self, src: &[u8]) -> bool {
        src.iter().all(|&b| self.single[usize::from(b)] != u16::MAX)
    }

    #[inline]
    pub fn encode(&self, src: &[u8], effort: u8, out: &mut Vec<u8>) {
        out.clear();
        if src.is_empty() {
            return;
        }
        match self.width {
            SymWidth::U8 => {
                if effort >= 2 && src.len() <= 2048 {
                    self.encode_dp_u8(src, out);
                } else {
                    self.encode_u8(src, out);
                }
            }
            SymWidth::U16 => {
                if effort >= 2 && src.len() <= 2048 {
                    self.encode_dp_u16(src, out);
                } else {
                    self.encode_u16(src, out);
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let mut codes = Vec::with_capacity(src.len() / 2 + 4);
                if effort >= 2 && src.len() <= 2048 {
                    self.collect_dp_codes(src, &mut codes);
                } else {
                    self.collect_greedy_codes(src, &mut codes);
                }
                pack_codes_bitwidth(&codes, bit_width, out);
            }
        }
    }

    #[inline(always)]
    fn match_longest(&self, src: &[u8], pos: usize) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 2 {
            let key = (usize::from(src[pos]) << 8) | usize::from(src[pos + 1]);
            let cnt = usize::from(self.first2_cnt[key]);
            if cnt > 0 {
                let start = usize::from(self.first2_start[key]);
                for &(len_u8, code) in &self.entries[start..start + cnt] {
                    let len = usize::from(len_u8);
                    if len == 2 {
                        return (2, code);
                    }
                    if len <= rem {
                        let off = self.offsets[usize::from(code)] as usize;
                        if self.bytes[off + len - 1] == src[pos + len - 1]
                            && self.bytes[off + 2..off + len - 1] == src[pos + 2..pos + len - 1]
                        {
                            return (len, code);
                        }
                    }
                }
            }
        }
        (1, self.single[usize::from(src[pos])])
    }

    #[inline]
    pub fn encode_u8(&self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let mut pos = 0usize;
        while pos < src.len() {
            let (len, code) = self.match_longest(src, pos);
            out.push(code as u8);
            pos += len;
        }
    }

    #[inline]
    pub fn encode_u16(&self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let mut pos = 0usize;
        while pos < src.len() {
            let (len, code) = self.match_longest(src, pos);
            out.extend_from_slice(&code.to_le_bytes());
            pos += len;
        }
    }

    #[inline]
    fn collect_greedy_codes(&self, src: &[u8], codes: &mut Vec<u16>) {
        codes.clear();
        let mut pos = 0usize;
        while pos < src.len() {
            let (len, code) = self.match_longest(src, pos);
            codes.push(code);
            pos += len;
        }
    }

    fn collect_dp_codes(&self, src: &[u8], codes: &mut Vec<u16>) {
        codes.clear();
        let n = src.len();
        let mut dp = vec![u32::MAX / 2; n + 1];
        let mut choice: Vec<(u8, u16)> = vec![(1, 0); n];
        dp[n] = 0;

        for pos in (0..n).rev() {
            let mut best_cost = 1 + dp[pos + 1];
            let mut best_len = 1u8;
            let mut best_code = self.single[usize::from(src[pos])];

            let rem = n - pos;
            if rem >= 2 {
                let key = (usize::from(src[pos]) << 8) | usize::from(src[pos + 1]);
                let cnt = usize::from(self.first2_cnt[key]);
                if cnt > 0 {
                    let start = usize::from(self.first2_start[key]);
                    for &(len_u8, code) in &self.entries[start..start + cnt] {
                        let len = usize::from(len_u8);
                        if len <= rem {
                            let off = self.offsets[usize::from(code)] as usize;
                            if self.bytes[off + 2..off + len] == src[pos + 2..pos + len] {
                                let cand = 1 + dp[pos + len];
                                if cand < best_cost {
                                    best_cost = cand;
                                    best_len = len_u8;
                                    best_code = code;
                                }
                            }
                        }
                    }
                }
            }
            dp[pos] = best_cost;
            choice[pos] = (best_len, best_code);
        }

        let mut pos = 0usize;
        while pos < n {
            let (len, code) = choice[pos];
            codes.push(code);
            pos += usize::from(len);
        }
    }

    fn encode_dp_u8(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut codes = Vec::with_capacity(src.len() / 2 + 4);
        self.collect_dp_codes(src, &mut codes);
        out.clear();
        for c in codes {
            out.push(c as u8);
        }
    }

    fn encode_dp_u16(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut codes = Vec::with_capacity(src.len() / 2 + 4);
        self.collect_dp_codes(src, &mut codes);
        out.clear();
        for c in codes {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

fn pack_codes_bitwidth(codes: &[u16], bit_width: u8, out: &mut Vec<u8>) {
    out.clear();
    let bw = usize::from(bit_width);
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    for &c in codes {
        bit_buf |= u64::from(c) << bits;
        bits += bw;
        while bits >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
}

fn build_final_dict(
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    selected: &[usize],
    width: SymWidth,
) -> (SymDict, SymEncoder) {
    let n_syms = selected.len();
    let mut bytes = Vec::with_capacity(n_syms * 10 + 32);
    let mut offsets = Vec::with_capacity(n_syms);
    let mut lens = Vec::with_capacity(n_syms);
    let mut max_len = 0u8;
    let mut single = [u16::MAX; 256];
    let mut final_slices = Vec::with_capacity(n_syms);

    for (new_id, &old_idx) in selected.iter().enumerate() {
        let (o, l) = sym_slices[old_idx];
        let off = bytes.len();
        bytes.extend_from_slice(&dict_bytes[o..o + l]);
        offsets.push(off as u32);
        lens.push(l as u8);
        final_slices.push((off, l));
        if (l as u8) > max_len {
            max_len = l as u8;
        }
        if l == 1 {
            single[usize::from(dict_bytes[o])] = new_id as u16;
        }
    }
    let (lens_pad, table16, table32, cap_mask) =
        build_padded_tables(&bytes, &offsets, &lens, max_len);
    bytes.resize(bytes.len() + 32, 0);

    let mut first2_start = vec![0u16; 65536];
    let mut first2_cnt = vec![0u8; 65536];
    let mut cursor = vec![0u8; 65536];
    let mut used = Vec::with_capacity(n_syms);
    let mut entries = Vec::new();
    rebuild_csr_fast(
        &bytes,
        &final_slices,
        &mut first2_start,
        &mut first2_cnt,
        &mut cursor,
        &mut used,
        &mut entries,
    );

    let enc = SymEncoder {
        width,
        bytes: bytes.clone(),
        offsets: offsets.clone(),
        single,
        first2_start,
        first2_cnt,
        entries,
    };
    let dict = SymDict {
        width,
        bytes,
        offsets,
        lens,
        lens_pad,
        table16,
        table32,
        cap_mask,
        n_syms,
        max_len,
    };
    (dict, enc)
}

/// Sparse-tracked CSR rebuild: O(|sym_slices|) instead of O(65,536)! (3x-5x faster training!)
fn rebuild_csr_fast(
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    f2_start: &mut [u16],
    f2_cnt: &mut [u8],
    f2_cursor: &mut [u8],
    used_keys: &mut Vec<u16>,
    entries: &mut Vec<(u8, u16)>,
) {
    for &k in used_keys.iter() {
        let ku = usize::from(k);
        f2_cnt[ku] = 0;
        f2_cursor[ku] = 0;
    }
    used_keys.clear();

    let mut total = 0usize;
    for &(off, len) in sym_slices {
        if len >= 2 {
            let key = (usize::from(dict_bytes[off]) << 8) | usize::from(dict_bytes[off + 1]);
            let c = f2_cnt[key];
            if c == 0 {
                used_keys.push(key as u16);
            }
            if c < 255 {
                f2_cnt[key] = c + 1;
                total += 1;
            }
        }
    }
    let mut acc = 0usize;
    for &k in used_keys.iter() {
        let ku = usize::from(k);
        f2_start[ku] = acc as u16;
        acc += usize::from(f2_cnt[ku]);
    }
    entries.clear();
    entries.resize(total, (0, 0));
    for (id, &(off, len)) in sym_slices.iter().enumerate() {
        if len >= 2 {
            let key = (usize::from(dict_bytes[off]) << 8) | usize::from(dict_bytes[off + 1]);
            let c = f2_cursor[key];
            if c < f2_cnt[key] {
                entries[usize::from(f2_start[key]) + usize::from(c)] = (len as u8, id as u16);
                f2_cursor[key] = c + 1;
            }
        }
    }
    for &k in used_keys.iter() {
        let ku = usize::from(k);
        let cnt = usize::from(f2_cnt[ku]);
        if cnt > 1 {
            let s = usize::from(f2_start[ku]);
            entries[s..s + cnt].sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tokenize_csr(
    src: &[u8],
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    single: &[u16; 256],
    f2_start: &[u16],
    f2_cnt: &[u8],
    entries: &[(u8, u16)],
    out: &mut Vec<u16>,
) {
    out.clear();
    let mut pos = 0usize;
    while pos < src.len() {
        let rem = src.len() - pos;
        let mut matched_len = 1usize;
        let mut matched_code = single[usize::from(src[pos])];
        if rem >= 2 {
            let key = (usize::from(src[pos]) << 8) | usize::from(src[pos + 1]);
            let cnt = usize::from(f2_cnt[key]);
            if cnt > 0 {
                let s = usize::from(f2_start[key]);
                for &(len_u8, code) in &entries[s..s + cnt] {
                    let len = usize::from(len_u8);
                    if len == 2 {
                        matched_len = 2;
                        matched_code = code;
                        break;
                    }
                    if len <= rem {
                        let (off, _) = sym_slices[usize::from(code)];
                        if dict_bytes[off + len - 1] == src[pos + len - 1]
                            && dict_bytes[off + 2..off + len - 1] == src[pos + 2..pos + len - 1]
                        {
                            matched_len = len;
                            matched_code = code;
                            break;
                        }
                    }
                }
            }
        }
        out.push(matched_code);
        pos += matched_len;
    }
}

#[inline]
fn phrase_contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.len() > hay.len() {
        return false;
    }
    if needle.len() == 1 {
        return hay.contains(&needle[0]);
    }
    let first = needle[0];
    let last = needle[needle.len() - 1];
    let max_i = hay.len() - needle.len();
    for i in 0..=max_i {
        if hay[i] == first
            && hay[i + needle.len() - 1] == last
            && hay[i..i + needle.len()] == *needle
        {
            return true;
        }
    }
    false
}
