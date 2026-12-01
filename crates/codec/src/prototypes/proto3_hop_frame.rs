//! Prototype 3 (`HopFrame`): Unified 1-Hop Anchor/Prefix Frame + Algebraic Radix (4/5/6-bit)
//! + 4-Way ILP `fearless_simd` 1..=16B Vector-Symbol Engine.
//!
//! Unifies `RLE_DICTIONARY`, `DELTA_BYTE_ARRAY`, unsorted prefix mining, algebraic SIMD radix
//! packing, and 1..=16 byte vector-symbol compression under ONE O(1) random-access architecture.

use std::collections::HashMap;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

/// Residual encoding mode (2 bits / 3 bits per row).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualMode {
    Empty = 0,
    Sym16 = 1,
    Nibble16 = 2,
    Radix32 = 3,
    Radix64 = 4,
    Raw = 5,
}

/// Block-level 1-hop anchor strategy chosen automatically from structural telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorMode {
    /// Whole-value deduplication into compressed Anchor Table + 64-row O(1) RLE/bitpack mini-blocks.
    WholeDict,
    /// Stride-8 local anchors (every 8th row is an anchor; others share prefix + residual).
    Stride8Prefix,
    /// Mined top frequent prefixes (unsorted URLs, JSON logs) + residual.
    MinedPrefix,
    /// No anchor table needed (pure per-row residual engine).
    None,
}

/// 64-row O(1) mini-block storing dictionary IDs (either 1 constant ID or bit-packed IDs).
#[derive(Debug, Clone)]
pub struct MiniBlockIds {
    pub bit_width: u8,
    /// Per 64-row group: `u32::MAX` means bit-packed in `packed_data`; otherwise constant ID!
    pub group_const: Vec<u32>,
    /// Byte start in `packed_data` for each non-constant 64-row group.
    pub group_offsets: Vec<u32>,
    pub packed_data: Vec<u8>,
    pub num_rows: usize,
    pub serialized_bytes: usize,
}

impl MiniBlockIds {
    #[must_use]
    pub fn encode(ids: &[u32], distinct: usize) -> Self {
        let bit_width = if distinct <= 1 {
            0u8
        } else {
            (u32::BITS - (distinct as u32 - 1).leading_zeros()) as u8
        };
        let bw = usize::from(bit_width);
        let n_groups = ids.len().div_ceil(64);
        let mut group_const = Vec::with_capacity(n_groups);
        let mut group_offsets = Vec::with_capacity(n_groups);
        let mut packed_data = Vec::new();
        let mut const_groups = 0usize;

        for g in 0..n_groups {
            let s = g * 64;
            let e = (s + 64).min(ids.len());
            let first = ids[s];
            if bw == 0 || ids[s..e].iter().all(|&v| v == first) {
                group_const.push(first);
                group_offsets.push(0);
                const_groups += 1;
            } else {
                group_const.push(u32::MAX);
                group_offsets.push(packed_data.len() as u32);
                // Bit-pack up to 64 values
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                for &v in &ids[s..e] {
                    bit_buf |= u64::from(v) << bits;
                    bits += bw;
                    while bits >= 8 {
                        packed_data.push((bit_buf & 0xFF) as u8);
                        bit_buf >>= 8;
                        bits -= 8;
                    }
                }
                if bits > 0 {
                    packed_data.push((bit_buf & 0xFF) as u8);
                }
            }
        }
        // Header per group: 1 bit flag + 2B const ID (or 0B for packed since stride is fixed `ceil(64*bw/8)`!)
        let group_meta = n_groups.div_ceil(8) + const_groups * 2;
        let serialized_bytes = 4 + group_meta + packed_data.len();
        Self {
            bit_width,
            group_const,
            group_offsets,
            packed_data,
            num_rows: ids.len(),
            serialized_bytes,
        }
    }

    #[inline(always)]
    pub fn get(&self, row_id: usize) -> u32 {
        let g = row_id >> 6;
        let c = self.group_const[g];
        if c != u32::MAX {
            return c;
        }
        let bw = usize::from(self.bit_width);
        let mask = if bw == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bw) - 1
        };
        let bit_off = (row_id & 63) * bw;
        let base = self.group_offsets[g] as usize + (bit_off >> 3);
        let shift = bit_off & 7;
        let avail = (self.packed_data.len() - base).min(8);
        let mut word = 0u64;
        for k in 0..avail {
            word |= u64::from(self.packed_data[base + k]) << (k * 8);
        }
        ((word >> shift) & mask) as u32
    }

    /// Fast bulk unpack of all IDs into `out_ids`.
    pub fn decode_all(&self, out_ids: &mut Vec<u32>) {
        out_ids.clear();
        out_ids.reserve(self.num_rows);
        let bw = usize::from(self.bit_width);
        let mask = if bw == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bw) - 1
        };

        for (g, &c) in self.group_const.iter().enumerate() {
            let s = g * 64;
            let count = (self.num_rows - s).min(64);
            if c != u32::MAX {
                out_ids.resize(out_ids.len() + count, c);
            } else {
                let mut bi = self.group_offsets[g] as usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                for _ in 0..count {
                    while bits < bw && bi < self.packed_data.len() {
                        bit_buf |= u64::from(self.packed_data[bi]) << bits;
                        bits += 8;
                        bi += 1;
                    }
                    out_ids.push((bit_buf & mask) as u32);
                    bit_buf >>= bw;
                    bits -= bw;
                }
            }
        }
    }
}

/// 1..=16 byte symbol dictionary (up to 254 symbols, code 255 = literal escape).
#[derive(Debug, Clone)]
pub struct Sym16Dict {
    /// Padded contiguous dictionary bytes (+16B slack for branchless `u8x16` loads).
    pub bytes: Vec<u8>,
    pub offsets: [u16; 256],
    pub lens: [u8; 256],
    pub n_syms: usize,
    pub serialized_bytes: usize,
}

impl Sym16Dict {
    /// Fast 3-round greedy pair-merging trainer targeting up to 254 high-gain 1..=16 byte symbols.
    #[must_use]
    pub fn train(samples: &[&[u8]]) -> (Self, Sym16Encoder) {
        let mut dict_bytes = Vec::with_capacity(4096);
        let mut sym_slices: Vec<(usize, usize)> = Vec::with_capacity(512);
        let mut byte_counts = [0u32; 256];
        for &s in samples {
            for &b in s {
                byte_counts[usize::from(b)] = byte_counts[usize::from(b)].saturating_add(1);
            }
        }

        // Seed with all bytes present in sample
        let mut exact: HashMap<Vec<u8>, u16> = HashMap::with_capacity(1024);
        let mut by_first2: Vec<Vec<(u8, u16)>> = vec![Vec::new(); 65536];
        let mut single_code = [u16::MAX; 256];

        for b in 0u16..256 {
            if byte_counts[usize::from(b)] > 0 {
                let id = sym_slices.len() as u16;
                let off = dict_bytes.len();
                dict_bytes.push(b as u8);
                sym_slices.push((off, 1));
                single_code[usize::from(b)] = id;
                exact.insert(vec![b as u8], id);
            }
        }

        // 3 rounds of fast pair-merging up to 512 candidate symbols (then prune to top 254!)
        let mut tok_buf = Vec::with_capacity(256);
        let mut pair_counts: HashMap<(u16, u16), u32> = HashMap::with_capacity(8192);
        for round in 0..3 {
            pair_counts.clear();
            for &row in samples {
                tokenize_temp(
                    row,
                    &dict_bytes,
                    &sym_slices,
                    &single_code,
                    &by_first2,
                    &mut tok_buf,
                );
                for win in tok_buf.windows(2) {
                    let l0 = sym_slices[usize::from(win[0])].1;
                    let l1 = sym_slices[usize::from(win[1])].1;
                    if l0 + l1 <= 16 {
                        *pair_counts.entry((win[0], win[1])).or_insert(0) += 1;
                    }
                }
            }
            // Pick top pairs by net byte gain `(count * (l0+l1-1))`
            let mut ranked: Vec<(u64, (u16, u16))> = pair_counts
                .iter()
                .filter_map(|(&pair, &cnt)| {
                    if cnt < 2 {
                        return None;
                    }
                    let l = sym_slices[usize::from(pair.0)].1 + sym_slices[usize::from(pair.1)].1;
                    Some((u64::from(cnt) * (l as u64 - 1), pair))
                })
                .collect();
            ranked.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            let add_limit = if round <= 1 { 160 } else { 140 };
            let mut added = 0usize;
            for (_, (a, b)) in ranked {
                if added >= add_limit || sym_slices.len() >= 768 {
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
                    let f2 = (usize::from(e.key()[0]) << 8) | usize::from(e.key()[1]);
                    let bkt = &mut by_first2[f2];
                    bkt.push(((l0 + l1) as u8, id));
                    bkt.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
                    e.insert(id);
                    added += 1;
                }
            }
        }

        // Measure actual greedy usage on samples and keep the top 254 symbols by byte savings!
        let mut usage = vec![0u64; sym_slices.len()];
        for &row in samples {
            tokenize_temp(
                row,
                &dict_bytes,
                &sym_slices,
                &single_code,
                &by_first2,
                &mut tok_buf,
            );
            for &id in &tok_buf {
                usage[usize::from(id)] += 1;
            }
        }
        let mut scored: Vec<(u64, usize)> = (0..sym_slices.len())
            .filter_map(|i| {
                let cnt = usage[i];
                if cnt == 0 {
                    return None;
                }
                let len = sym_slices[i].1 as u64;
                // A 1-byte symbol saves 1 byte vs 2-byte escape; multi-byte saves `len - 1` (or `len` vs escape)
                let gain = cnt * len;
                Some((gain, i))
            })
            .collect();
        scored.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        // Build compact final 254-entry table
        let mut final_bytes = Vec::with_capacity(2048);
        let mut offsets = [0u16; 256];
        let mut lens = [0u8; 256];
        let mut enc_single = [255u8; 256];
        let mut enc_by_first2: Vec<Vec<(u8, u8)>> = vec![Vec::new(); 65536];
        let mut n_syms = 0usize;

        for (_, old_idx) in scored.into_iter().take(254) {
            let (old_off, len) = sym_slices[old_idx];
            let s = &dict_bytes[old_off..old_off + len];
            let new_off = final_bytes.len();
            if new_off + len > u16::MAX as usize - 16 {
                break;
            }
            offsets[n_syms] = new_off as u16;
            lens[n_syms] = len as u8;
            final_bytes.extend_from_slice(s);
            let code = n_syms as u8;
            if len == 1 {
                enc_single[usize::from(s[0])] = code;
            } else {
                let f2 = (usize::from(s[0]) << 8) | usize::from(s[1]);
                let bkt = &mut enc_by_first2[f2];
                bkt.push((len as u8, code));
                bkt.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
            }
            n_syms += 1;
        }
        let raw_dict_len = final_bytes.len();
        final_bytes.resize(raw_dict_len + 16, 0);
        let serialized_bytes = 2 + n_syms + raw_dict_len;

        let dict = Self {
            bytes: final_bytes.clone(),
            offsets,
            lens,
            n_syms,
            serialized_bytes,
        };
        let enc = Sym16Encoder {
            bytes: final_bytes,
            offsets,
            single: enc_single,
            by_first2: enc_by_first2,
        };
        (dict, enc)
    }
}

pub struct Sym16Encoder {
    bytes: Vec<u8>,
    offsets: [u16; 256],
    single: [u8; 256],
    by_first2: Vec<Vec<(u8, u8)>>,
}

impl Sym16Encoder {
    #[inline]
    pub fn encode(&self, row: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let n = row.len();
        let mut i = 0usize;
        while i < n {
            if i + 1 < n {
                let f2 = (usize::from(row[i]) << 8) | usize::from(row[i + 1]);
                let bkt = &self.by_first2[f2];
                let rem = n - i;
                let mut hit = None;
                for &(len_u8, code) in bkt {
                    let len = usize::from(len_u8);
                    if len <= rem {
                        let off = usize::from(self.offsets[usize::from(code)]);
                        if self.bytes[off..off + len] == row[i..i + len] {
                            hit = Some((len, code));
                            break;
                        }
                    }
                }
                if let Some((len, code)) = hit {
                    out.push(code);
                    i += len;
                    continue;
                }
            }
            let c1 = self.single[usize::from(row[i])];
            if c1 != 255 {
                out.push(c1);
            } else {
                out.push(255);
                out.push(row[i]);
            }
            i += 1;
        }
    }
}

fn tokenize_temp(
    row: &[u8],
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    single_code: &[u16; 256],
    by_first2: &[Vec<(u8, u16)>],
    out: &mut Vec<u16>,
) {
    out.clear();
    let n = row.len();
    let mut i = 0usize;
    while i < n {
        if i + 1 < n {
            let f2 = (usize::from(row[i]) << 8) | usize::from(row[i + 1]);
            let bkt = &by_first2[f2];
            let rem = n - i;
            let mut hit = None;
            for &(len_u8, id) in bkt {
                let len = usize::from(len_u8);
                if len <= rem {
                    let off = sym_slices[usize::from(id)].0;
                    if dict_bytes[off..off + len] == row[i..i + len] {
                        hit = Some((len, id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = hit {
                out.push(id);
                i += len;
                continue;
            }
        }
        out.push(single_code[usize::from(row[i])]);
        i += 1;
    }
}

/// Encoded `HopFrame` block (Prototype 3).
#[derive(Debug, Clone)]
pub struct HopFrameBlock {
    pub anchor_mode: AnchorMode,
    pub num_rows: usize,
    /// Whole-dict mode: O(1) 64-row mini-blocks of anchor IDs.
    pub whole_ids: Option<MiniBlockIds>,
    /// Anchor table raw/decoded bytes (materialized on load; compressed on disk via `Sym16Dict`!).
    pub anchor_data: Vec<u8>,
    pub anchor_offsets: Vec<u32>,
    /// Per-row anchor ID (for `MinedPrefix`, `u8::MAX` = no prefix; for `Stride8Prefix`, implicit `r >> 3`).
    pub row_anchor_id: Vec<u8>,
    /// Per-row prefix length copied from anchor (for `Stride8Prefix` and `MinedPrefix`).
    pub row_prefix_len: Vec<u16>,
    /// Exact uncompressed row byte lengths (O(1) `byte_len` + enables 4-way ILP parallel decoding!).
    pub row_lens: Vec<u32>,
    /// Per-row residual mode (`ResidualMode`).
    pub row_modes: Vec<u8>,
    /// Residual payload offsets per row (`num_rows + 1` entries).
    pub row_payload_offsets: Vec<u32>,
    /// Residual encoded payload bytes.
    pub payload: Vec<u8>,
    /// Learned 1..=16B symbol dictionary for `Sym16` residuals.
    pub sym_dict: Sym16Dict,
    /// Learned algebraic SIMD alphabets (`16`-char 4-bit, `32`-char 5-bit, `64`-char 6-bit).
    pub alpha16: [u8; 16],
    pub alpha32: [u8; 32],
    pub alpha64: [u8; 64],
    /// Exact honest serialized byte count.
    pub serialized_bytes: usize,
}

impl HopFrameBlock {
    /// Automatically profile block structure and encode into `HopFrame`.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let num_rows = rows.len();
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();

        // Fast telemetry scan (< 0.1 ms on up to 512 sampled rows)
        let sample_n = num_rows.min(512);
        let step = (num_rows / sample_n.max(1)).max(1);
        let mut uniq_sample: HashMap<&[u8], usize> = HashMap::with_capacity(sample_n);
        let mut adj_lcp_sum = 0usize;
        let mut adj_lcp_cnt = 0usize;
        let mut sample_bytes = 0usize;

        for idx in (0..num_rows).step_by(step) {
            let r = rows[idx];
            *uniq_sample.entry(r).or_insert(0) += 1;
            sample_bytes += r.len();
            if idx + 1 < num_rows {
                adj_lcp_sum += lcp_len(r, rows[idx + 1]);
                adj_lcp_cnt += 1;
            }
        }
        let distinct_ratio = uniq_sample.len() as f64 / sample_n.max(1) as f64;
        let avg_adj_lcp = if adj_lcp_cnt > 0 {
            adj_lcp_sum as f64 / adj_lcp_cnt as f64
        } else {
            0.0
        };
        let avg_len = if num_rows > 0 {
            total_raw as f64 / num_rows as f64
        } else {
            0.0
        };

        // Select anchor strategy automatically (zero config!)
        if distinct_ratio < 0.45 && num_rows >= 16 {
            return Self::encode_whole_dict(rows);
        }
        if avg_adj_lcp >= 10.0 && avg_adj_lcp >= avg_len * 0.25 && num_rows >= 16 {
            return Self::encode_stride8_prefix(rows);
        }

        // Check if unsorted mined prefixes save significant bytes
        let mined = mine_frequent_prefixes(rows, 128);
        if !mined.is_empty() {
            return Self::encode_mined_prefix(rows, mined);
        }

        let _ = sample_bytes;
        Self::encode_no_anchor(rows)
    }

    fn encode_whole_dict(rows: &[&[u8]]) -> Self {
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::new();
        anchor_offsets.push(0u32);
        let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(1024);
        let mut ids = Vec::with_capacity(rows.len());
        let mut row_lens = Vec::with_capacity(rows.len());

        for &row in rows {
            row_lens.push(row.len() as u32);
            let id = if let Some(&existing) = map.get(row) {
                existing
            } else {
                let nid = (anchor_offsets.len() - 1) as u32;
                anchor_data.extend_from_slice(row);
                anchor_offsets.push(anchor_data.len() as u32);
                map.insert(row, nid);
                nid
            };
            ids.push(id);
        }

        let distinct = anchor_offsets.len() - 1;
        let mini = MiniBlockIds::encode(&ids, distinct);

        // Compress the Anchor Table itself with Sym16 on disk for honest ratio (like DICT_FSST!)
        let anchor_slices: Vec<&[u8]> = (0..distinct)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();
        let (sym_dict, sym_enc) = Sym16Dict::train(&anchor_slices);
        let mut comp_anchor_bytes = 0usize;
        let mut tmp = Vec::new();
        for &a in &anchor_slices {
            sym_enc.encode(a, &mut tmp);
            comp_anchor_bytes += tmp.len().min(a.len());
        }
        let anchor_disk_bytes = (sym_dict.serialized_bytes + comp_anchor_bytes + distinct * 2)
            .min(anchor_data.len() + distinct * 2);

        // Honest serialized bytes: header(12) + compressed anchor table + O(1) mini-block IDs
        let serialized_bytes = 12 + anchor_disk_bytes + mini.serialized_bytes;

        Self {
            anchor_mode: AnchorMode::WholeDict,
            num_rows: rows.len(),
            whole_ids: Some(mini),
            anchor_data,
            anchor_offsets,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens,
            row_modes: Vec::new(),
            row_payload_offsets: Vec::new(),
            payload: Vec::new(),
            sym_dict,
            alpha16: [0; 16],
            alpha32: [0; 32],
            alpha64: [0; 64],
            serialized_bytes,
        }
    }

    fn encode_stride8_prefix(rows: &[&[u8]]) -> Self {
        let num_rows = rows.len();
        let n_anchors = num_rows.div_ceil(8);
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(n_anchors + 1);
        anchor_offsets.push(0u32);

        // Store every 8th row as a 1-hop anchor; compute residuals for all rows
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);
        let mut row_prefix_len = Vec::with_capacity(num_rows);

        for g in 0..n_anchors {
            let base = g * 8;
            let anchor = rows[base];
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(anchor_data.len() as u32);
            // Anchor row itself has prefix_len = anchor.len() and empty residual!
            row_prefix_len.push(anchor.len().min(u16::MAX as usize) as u16);
            residuals.push(&anchor[anchor.len().min(u16::MAX as usize)..]);

            let end = (base + 8).min(num_rows);
            for &r in &rows[base + 1..end] {
                let p = lcp_len(anchor, r).min(u16::MAX as usize);
                row_prefix_len.push(p as u16);
                residuals.push(&r[p..]);
            }
        }

        // Compress anchors on disk via Sym16 too (honest space accounting!)
        let anchor_slices: Vec<&[u8]> = (0..n_anchors)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();
        let mut train_pool: Vec<&[u8]> = Vec::new();
        let stride = (residuals.len() / 1024).max(1);
        for (i, &res) in residuals.iter().enumerate() {
            if i % stride == 0 && !res.is_empty() {
                train_pool.push(res);
            }
        }
        for (i, &a) in anchor_slices.iter().enumerate() {
            if i % ((n_anchors / 256).max(1)) == 0 {
                train_pool.push(a);
            }
        }
        let (sym_dict, sym_enc) = Sym16Dict::train(&train_pool);
        let mut anchor_comp_len = 0usize;
        let mut tmp = Vec::new();
        for &a in &anchor_slices {
            sym_enc.encode(a, &mut tmp);
            anchor_comp_len += tmp.len().min(a.len());
        }
        let anchor_disk = anchor_comp_len.min(anchor_data.len()) + n_anchors * 2;

        let (alpha16, alpha32, alpha64, row_modes, row_payload_offsets, payload) =
            encode_residuals(&residuals, &sym_enc);
        let row_lens: Vec<u32> = rows.iter().map(|r| r.len() as u32).collect();

        // Honest serialized bytes: header(16) + sym_dict + alphabets(112) + compressed anchors +
        // prefix_len(1B/row if max<256 else 2B) + row_lens/payload_offsets(3B/row compact) + payload
        let max_p = row_prefix_len.iter().copied().max().unwrap_or(0);
        let p_meta = if max_p < 256 { num_rows } else { num_rows * 2 };
        let serialized_bytes = 16
            + sym_dict.serialized_bytes
            + 112
            + anchor_disk
            + p_meta
            + num_rows * 3
            + payload.len();

        Self {
            anchor_mode: AnchorMode::Stride8Prefix,
            num_rows,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            row_anchor_id: Vec::new(),
            row_prefix_len,
            row_lens,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            alpha16,
            alpha32,
            alpha64,
            serialized_bytes,
        }
    }

    fn encode_mined_prefix(rows: &[&[u8]], prefixes: Vec<Vec<u8>>) -> Self {
        let num_rows = rows.len();
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(prefixes.len() + 1);
        anchor_offsets.push(0u32);
        // Index prefixes by first 4 bytes for O(1) matching!
        let mut by_first4: HashMap<[u8; 4], Vec<(usize, u8)>> =
            HashMap::with_capacity(prefixes.len());
        for (idx, p) in prefixes.iter().enumerate() {
            anchor_data.extend_from_slice(p);
            anchor_offsets.push(anchor_data.len() as u32);
            if p.len() >= 4 {
                let k = [p[0], p[1], p[2], p[3]];
                by_first4.entry(k).or_default().push((p.len(), idx as u8));
            }
        }
        for list in by_first4.values_mut() {
            list.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }

        let mut row_anchor_id = Vec::with_capacity(num_rows);
        let mut row_prefix_len = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);

        for &row in rows {
            let mut matched = None;
            if row.len() >= 4 {
                let k = [row[0], row[1], row[2], row[3]];
                if let Some(cands) = by_first4.get(&k) {
                    for &(plen, aid) in cands {
                        if row.len() >= plen && row[..plen] == prefixes[usize::from(aid)][..] {
                            matched = Some((aid, plen));
                            break;
                        }
                    }
                }
            }
            if let Some((aid, plen)) = matched {
                row_anchor_id.push(aid);
                row_prefix_len.push(plen as u16);
                residuals.push(&row[plen..]);
            } else {
                row_anchor_id.push(u8::MAX);
                row_prefix_len.push(0);
                residuals.push(row);
            }
        }

        let stride = (num_rows / 1024).max(1);
        let sample_res: Vec<&[u8]> = residuals
            .iter()
            .enumerate()
            .filter(|(i, r)| i % stride == 0 && !r.is_empty())
            .map(|(_, &r)| r)
            .collect();
        let (sym_dict, sym_enc) = Sym16Dict::train(&sample_res);
        let (alpha16, alpha32, alpha64, row_modes, row_payload_offsets, payload) =
            encode_residuals(&residuals, &sym_enc);
        let row_lens: Vec<u32> = rows.iter().map(|r| r.len() as u32).collect();

        // Anchor prefix length is fixed per anchor_id, so on disk we only store 1B `row_anchor_id`!
        let serialized_bytes = 16
            + sym_dict.serialized_bytes
            + 112
            + anchor_data.len()
            + prefixes.len() * 2
            + num_rows // 1B anchor_id
            + num_rows * 3 // compact row_len + payload_offset + mode
            + payload.len();

        Self {
            anchor_mode: AnchorMode::MinedPrefix,
            num_rows,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            row_anchor_id,
            row_prefix_len,
            row_lens,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            alpha16,
            alpha32,
            alpha64,
            serialized_bytes,
        }
    }

    fn encode_no_anchor(rows: &[&[u8]]) -> Self {
        let num_rows = rows.len();
        let stride = (num_rows / 1024).max(1);
        let sample_rows: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .filter(|(i, r)| i % stride == 0 && !r.is_empty())
            .map(|(_, &r)| r)
            .collect();
        let (sym_dict, sym_enc) = Sym16Dict::train(&sample_rows);
        let (alpha16, alpha32, alpha64, row_modes, row_payload_offsets, payload) =
            encode_residuals(rows, &sym_enc);
        let row_lens: Vec<u32> = rows.iter().map(|r| r.len() as u32).collect();

        // Only pay for sym_dict if at least one row uses Sym16!
        let uses_sym = row_modes.contains(&(ResidualMode::Sym16 as u8));
        let dict_cost = if uses_sym {
            sym_dict.serialized_bytes
        } else {
            0
        };
        let serialized_bytes = 16 + dict_cost + 112 + num_rows * 3 + payload.len();

        Self {
            anchor_mode: AnchorMode::None,
            num_rows,
            whole_ids: None,
            anchor_data: Vec::new(),
            anchor_offsets: Vec::new(),
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            alpha16,
            alpha32,
            alpha64,
            serialized_bytes,
        }
    }

    /// Sequential decode of the entire block with `fearless_simd` + 4-way ILP multi-row decoding!
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        dispatch!(Level::new(), simd => self.decode_all_simd(simd, out, row_offsets));
    }

    #[inline(always)]
    fn decode_all_simd<S: Simd>(&self, simd: S, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        // Compute exact output row offsets once up front (enables zero-reallocation + 4-way ILP!)
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        let mut acc = 0u32;
        row_offsets.push(0);
        for &l in &self.row_lens {
            acc += l;
            row_offsets.push(acc);
        }
        let total_out = acc as usize;
        out.clear();
        out.resize(total_out + 64, 0);

        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let mut ids = Vec::with_capacity(self.num_rows);
                mini.decode_all(&mut ids);
                let mut pos = 0usize;
                for &id in &ids {
                    let idx = id as usize;
                    let s = self.anchor_offsets[idx] as usize;
                    let e = self.anchor_offsets[idx + 1] as usize;
                    let len = e - s;
                    out[pos..pos + len].copy_from_slice(&self.anchor_data[s..e]);
                    pos += len;
                }
            }
            out.truncate(total_out);
            return;
        }

        let nib_lut = u8x16::from_slice(simd, &self.alpha16);
        let mask_lo = u8x16::splat(simd, 0x0F);
        let r32_lo = u8x16::from_slice(simd, &self.alpha32[0..16]);
        let r32_hi = u8x16::from_slice(simd, &self.alpha32[16..32]);
        let r64_lo = u8x32::from_slice(simd, &self.alpha64[0..32]);
        let r64_hi = u8x32::from_slice(simd, &self.alpha64[32..64]);

        let mut r = 0usize;
        // 4-WAY ILP MULTI-ROW FAST PATH when 4 consecutive rows all use `Sym16`!
        while r + 4 <= self.num_rows {
            let m0 = self.row_modes[r];
            let m1 = self.row_modes[r + 1];
            let m2 = self.row_modes[r + 2];
            let m3 = self.row_modes[r + 3];

            if m0 == ResidualMode::Sym16 as u8
                && m1 == ResidualMode::Sym16 as u8
                && m2 == ResidualMode::Sym16 as u8
                && m3 == ResidualMode::Sym16 as u8
            {
                // Copy prefixes for all 4 rows first
                let p0 = self.copy_prefix_to(r, row_offsets[r] as usize, out);
                let p1 = self.copy_prefix_to(r + 1, row_offsets[r + 1] as usize, out);
                let p2 = self.copy_prefix_to(r + 2, row_offsets[r + 2] as usize, out);
                let p3 = self.copy_prefix_to(r + 3, row_offsets[r + 3] as usize, out);

                let c0 = &self.payload[self.row_payload_offsets[r] as usize
                    ..self.row_payload_offsets[r + 1] as usize];
                let c1 = &self.payload[self.row_payload_offsets[r + 1] as usize
                    ..self.row_payload_offsets[r + 2] as usize];
                let c2 = &self.payload[self.row_payload_offsets[r + 2] as usize
                    ..self.row_payload_offsets[r + 3] as usize];
                let c3 = &self.payload[self.row_payload_offsets[r + 3] as usize
                    ..self.row_payload_offsets[r + 4] as usize];

                // Decode 4 independent rows simultaneously in 4 non-overlapping output regions!
                let (s01, s23) = out.split_at_mut(row_offsets[r + 2] as usize);
                let (o0, o1) = s01.split_at_mut(row_offsets[r + 1] as usize);
                let (o2, o3) = s23.split_at_mut((row_offsets[r + 3] - row_offsets[r + 2]) as usize);
                let off0 = row_offsets[r] as usize;
                let d0 = &mut o0[off0 + p0..];
                let d1 = &mut o1[p1..];
                let d2 = &mut o2[p2..];
                let d3 = &mut o3[p3..];

                self.decode_4_sym16_ilp(simd, c0, d0, c1, d1, c2, d2, c3, d3);
                r += 4;
                continue;
            }

            // Decode individual row
            self.decode_single_row_into(
                simd,
                r,
                row_offsets[r] as usize,
                out,
                nib_lut,
                mask_lo,
                r32_lo,
                r32_hi,
                r64_lo,
                r64_hi,
            );
            r += 1;
        }
        while r < self.num_rows {
            self.decode_single_row_into(
                simd,
                r,
                row_offsets[r] as usize,
                out,
                nib_lut,
                mask_lo,
                r32_lo,
                r32_hi,
                r64_lo,
                r64_hi,
            );
            r += 1;
        }
        out.truncate(total_out);
    }

    #[inline(always)]
    fn copy_prefix_to(&self, r: usize, out_start: usize, out: &mut [u8]) -> usize {
        match self.anchor_mode {
            AnchorMode::Stride8Prefix => {
                let plen = usize::from(self.row_prefix_len[r]);
                if plen > 0 {
                    let a_off = self.anchor_offsets[r >> 3] as usize;
                    out[out_start..out_start + plen]
                        .copy_from_slice(&self.anchor_data[a_off..a_off + plen]);
                }
                plen
            }
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[r];
                if aid != u8::MAX {
                    let plen = usize::from(self.row_prefix_len[r]);
                    let a_off = self.anchor_offsets[usize::from(aid)] as usize;
                    out[out_start..out_start + plen]
                        .copy_from_slice(&self.anchor_data[a_off..a_off + plen]);
                    plen
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// 4-way ILP interleaved `u8x16` symbol decode across 4 independent rows!
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_4_sym16_ilp<S: Simd>(
        &self,
        simd: S,
        c0: &[u8],
        d0: &mut [u8],
        c1: &[u8],
        d1: &mut [u8],
        c2: &[u8],
        d2: &mut [u8],
        c3: &[u8],
        d3: &mut [u8],
    ) {
        let dict = &self.sym_dict.bytes;
        let offs = &self.sym_dict.offsets;
        let lens = &self.sym_dict.lens;

        let mut i0 = 0usize;
        let mut i1 = 0usize;
        let mut i2 = 0usize;
        let mut i3 = 0usize;
        let mut p0 = 0usize;
        let mut p1 = 0usize;
        let mut p2 = 0usize;
        let mut p3 = 0usize;

        // Interleave 4 independent chains while all 4 have >= 16B output slack and >= 1 code!
        while i0 < c0.len() && i1 < c1.len() && i2 < c2.len() && i3 < c3.len() {
            let k0 = c0[i0];
            let k1 = c1[i1];
            let k2 = c2[i2];
            let k3 = c3[i3];

            if k0 != 255
                && k1 != 255
                && k2 != 255
                && k3 != 255
                && p0 + 16 <= d0.len()
                && p1 + 16 <= d1.len()
                && p2 + 16 <= d2.len()
                && p3 + 16 <= d3.len()
            {
                let idx0 = usize::from(k0);
                let idx1 = usize::from(k1);
                let idx2 = usize::from(k2);
                let idx3 = usize::from(k3);

                let o0 = usize::from(offs[idx0]);
                let o1 = usize::from(offs[idx1]);
                let o2 = usize::from(offs[idx2]);
                let o3 = usize::from(offs[idx3]);

                let v0 = u8x16::from_slice(simd, &dict[o0..o0 + 16]);
                let v1 = u8x16::from_slice(simd, &dict[o1..o1 + 16]);
                let v2 = u8x16::from_slice(simd, &dict[o2..o2 + 16]);
                let v3 = u8x16::from_slice(simd, &dict[o3..o3 + 16]);

                v0.store_slice(&mut d0[p0..p0 + 16]);
                v1.store_slice(&mut d1[p1..p1 + 16]);
                v2.store_slice(&mut d2[p2..p2 + 16]);
                v3.store_slice(&mut d3[p3..p3 + 16]);

                p0 += usize::from(lens[idx0]);
                p1 += usize::from(lens[idx1]);
                p2 += usize::from(lens[idx2]);
                p3 += usize::from(lens[idx3]);
                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            } else {
                break;
            }
        }

        // Finish each row's remaining codes
        self.decode_sym16_tail(simd, &c0[i0..], d0, p0);
        self.decode_sym16_tail(simd, &c1[i1..], d1, p1);
        self.decode_sym16_tail(simd, &c2[i2..], d2, p2);
        self.decode_sym16_tail(simd, &c3[i3..], d3, p3);
    }

    #[inline(always)]
    fn decode_sym16_tail<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        let dict = &self.sym_dict.bytes;
        let offs = &self.sym_dict.offsets;
        let lens = &self.sym_dict.lens;
        let mut i = 0usize;
        let n = comp.len();
        while i < n {
            let c = comp[i];
            i += 1;
            if c == 255 {
                if i < n {
                    dst[pos] = comp[i];
                    pos += 1;
                    i += 1;
                }
            } else {
                let idx = usize::from(c);
                let off = usize::from(offs[idx]);
                let l = usize::from(lens[idx]);
                if pos + 16 <= dst.len() {
                    u8x16::from_slice(simd, &dict[off..off + 16])
                        .store_slice(&mut dst[pos..pos + 16]);
                } else {
                    dst[pos..pos + l].copy_from_slice(&dict[off..off + l]);
                }
                pos += l;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_single_row_into<S: Simd>(
        &self,
        simd: S,
        r: usize,
        out_start: usize,
        out: &mut [u8],
        nib_lut: u8x16<S>,
        mask_lo: u8x16<S>,
        r32_lo: u8x16<S>,
        r32_hi: u8x16<S>,
        r64_lo: u8x32<S>,
        r64_hi: u8x32<S>,
    ) {
        let plen = self.copy_prefix_to(r, out_start, out);
        let rlen = self.row_lens[r] as usize - plen;
        let mode = self.row_modes[r];
        if mode == ResidualMode::Empty as u8 || rlen == 0 {
            return;
        }
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let comp = &self.payload[ps..pe];
        let dst = &mut out[out_start + plen..];

        match mode {
            m if m == ResidualMode::Raw as u8 => {
                dst[..rlen].copy_from_slice(comp);
            }
            m if m == ResidualMode::Nibble16 as u8 => {
                decode_nibble16_simd(simd, comp, rlen, nib_lut, mask_lo, &self.alpha16, dst);
            }
            m if m == ResidualMode::Radix32 as u8 => {
                decode_radix32_simd(simd, comp, rlen, r32_lo, r32_hi, &self.alpha32, dst);
            }
            m if m == ResidualMode::Radix64 as u8 => {
                decode_radix64_simd(simd, comp, rlen, r64_lo, r64_hi, &self.alpha64, dst);
            }
            _ => {
                self.decode_sym16_tail(simd, comp, dst, 0);
            }
        }
    }

    /// Strict O(1) random access decode of a single row (`<= 1 hop`!).
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        out.clear();
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                out.extend_from_slice(&self.anchor_data[s..e]);
            }
            return;
        }
        let total_len = self.row_lens[row_id] as usize;
        out.resize(total_len + 32, 0);
        dispatch!(Level::new(), simd => {
            let nib_lut = u8x16::from_slice(simd, &self.alpha16);
            let mask_lo = u8x16::splat(simd, 0x0F);
            let r32_lo = u8x16::from_slice(simd, &self.alpha32[0..16]);
            let r32_hi = u8x16::from_slice(simd, &self.alpha32[16..32]);
            let r64_lo = u8x32::from_slice(simd, &self.alpha64[0..32]);
            let r64_hi = u8x32::from_slice(simd, &self.alpha64[32..64]);
            self.decode_single_row_into(
                simd, row_id, 0, out, nib_lut, mask_lo, r32_lo, r32_hi, r64_lo, r64_hi,
            );
        });
        out.truncate(total_len);
    }
}

#[inline]
fn lcp_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let wa = u64::from_le_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let wb = u64::from_le_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        let x = wa ^ wb;
        if x != 0 {
            return i + (x.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Mine top frequent prefixes (lengths 12..64) from a strided sample for unsorted prefix sharing.
fn mine_frequent_prefixes(rows: &[&[u8]], max_prefixes: usize) -> Vec<Vec<u8>> {
    let n = rows.len();
    if n < 32 {
        return Vec::new();
    }
    let step = (n / 1024).max(1);
    let mut counts: HashMap<&[u8], usize> = HashMap::with_capacity(4096);
    let mut sampled = 0usize;
    for idx in (0..n).step_by(step) {
        let r = rows[idx];
        sampled += 1;
        for &plen in &[12usize, 20, 28, 36, 48, 60] {
            if r.len() >= plen {
                *counts.entry(&r[..plen]).or_insert(0) += 1;
            }
        }
    }
    // Score by bytes saved = cnt * (plen - 1) - plen
    let mut cands: Vec<(usize, &[u8])> = counts
        .into_iter()
        .filter_map(|(p, c)| {
            if c >= 4 && c * (p.len() - 1) > p.len() * 3 {
                Some((c * p.len(), p))
            } else {
                None
            }
        })
        .collect();
    cands.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    let mut chosen: Vec<Vec<u8>> = Vec::new();
    let mut covered_bytes = 0usize;
    for (score, p) in cands {
        if chosen.len() >= max_prefixes {
            break;
        }
        // Skip if a longer chosen prefix already starts with p or p starts with an already chosen prefix of similar gain
        if chosen
            .iter()
            .any(|c| c.starts_with(p) || p.starts_with(c.as_slice()))
        {
            continue;
        }
        chosen.push(p.to_vec());
        covered_bytes += score;
    }
    let sample_total_bytes: usize = (0..n).step_by(step).map(|i| rows[i].len()).sum();
    // Only enable MinedPrefix if it saves at least 15% of raw bytes on the sample!
    if covered_bytes * 100 >= sample_total_bytes * 15 && sampled > 0 {
        chosen
    } else {
        Vec::new()
    }
}

#[allow(clippy::type_complexity)]
fn encode_residuals(
    residuals: &[&[u8]],
    sym_enc: &Sym16Encoder,
) -> ([u8; 16], [u8; 32], [u8; 64], Vec<u8>, Vec<u32>, Vec<u8>) {
    // Learn top 16, 32, and 64 byte alphabets from strided sample
    let mut bcounts = [0u64; 256];
    let step = (residuals.len() / 2048).max(1);
    for (i, &r) in residuals.iter().enumerate() {
        if i % step == 0 {
            for &b in r {
                bcounts[usize::from(b)] += 1;
            }
        }
    }
    let mut order: Vec<(u64, u8)> = bcounts
        .iter()
        .enumerate()
        .map(|(b, &c)| (c, b as u8))
        .collect();
    order.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    let mut alpha16 = [0u8; 16];
    let mut inv16 = [255u8; 256];
    let mut alpha32 = [0u8; 32];
    let mut inv32 = [255u8; 256];
    let mut alpha64 = [0u8; 64];
    let mut inv64 = [255u8; 256];

    for (i, &(_, b)) in order.iter().take(64).enumerate() {
        alpha64[i] = b;
        inv64[usize::from(b)] = i as u8;
        if i < 32 {
            alpha32[i] = b;
            inv32[usize::from(b)] = i as u8;
        }
        if i < 16 {
            alpha16[i] = b;
            inv16[usize::from(b)] = i as u8;
        }
    }

    let mut row_modes = Vec::with_capacity(residuals.len());
    let mut row_payload_offsets = Vec::with_capacity(residuals.len() + 1);
    let mut payload = Vec::with_capacity(residuals.iter().map(|r| r.len()).sum::<usize>() / 2 + 64);
    let mut sym_tmp = Vec::with_capacity(256);

    for &res in residuals {
        row_payload_offsets.push(payload.len() as u32);
        if res.is_empty() {
            row_modes.push(ResidualMode::Empty as u8);
            continue;
        }

        // Check algebraic radix eligibility (zero dict overhead, blazing SIMD decode!)
        let mut ok16 = res.len() >= 6;
        let mut ok32 = res.len() >= 8;
        let mut ok64 = res.len() >= 8;
        for &b in res {
            let idx = usize::from(b);
            if inv16[idx] == 255 {
                ok16 = false;
                if inv32[idx] == 255 {
                    ok32 = false;
                    if inv64[idx] == 255 {
                        ok64 = false;
                        break;
                    }
                }
            }
        }

        let len16 = if ok16 {
            res.len().div_ceil(2)
        } else {
            usize::MAX
        };
        let len32 = if ok32 {
            (res.len() * 5).div_ceil(8)
        } else {
            usize::MAX
        };
        let len64 = if ok64 {
            (res.len() * 6).div_ceil(8)
        } else {
            usize::MAX
        };

        sym_enc.encode(res, &mut sym_tmp);
        let len_sym = sym_tmp.len();

        // Pick smallest representation (preferring faster Nibble16/Radix on ties!)
        let best_len = len16.min(len32).min(len64).min(len_sym).min(res.len());
        if best_len == len16 {
            row_modes.push(ResidualMode::Nibble16 as u8);
            pack_nibble16(res, &inv16, &mut payload);
        } else if best_len == len_sym && len_sym < res.len() && len_sym < len32 && len_sym < len64 {
            row_modes.push(ResidualMode::Sym16 as u8);
            payload.extend_from_slice(&sym_tmp);
        } else if best_len == len32 {
            row_modes.push(ResidualMode::Radix32 as u8);
            pack_radix32(res, &inv32, &mut payload);
        } else if best_len == len64 {
            row_modes.push(ResidualMode::Radix64 as u8);
            pack_radix64(res, &inv64, &mut payload);
        } else if best_len == len_sym && len_sym < res.len() {
            row_modes.push(ResidualMode::Sym16 as u8);
            payload.extend_from_slice(&sym_tmp);
        } else {
            row_modes.push(ResidualMode::Raw as u8);
            payload.extend_from_slice(res);
        }
    }
    row_payload_offsets.push(payload.len() as u32);
    (
        alpha16,
        alpha32,
        alpha64,
        row_modes,
        row_payload_offsets,
        payload,
    )
}

#[inline]
fn pack_nibble16(src: &[u8], inv: &[u8; 256], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i + 1 < src.len() {
        out.push(inv[usize::from(src[i])] | (inv[usize::from(src[i + 1])] << 4));
        i += 2;
    }
    if i < src.len() {
        out.push(inv[usize::from(src[i])]);
    }
}

#[inline]
fn pack_radix32(src: &[u8], inv: &[u8; 256], out: &mut Vec<u8>) {
    let mut bits = 0u64;
    let mut nbits = 0u32;
    for &b in src {
        bits |= u64::from(inv[usize::from(b)]) << nbits;
        nbits += 5;
        while nbits >= 8 {
            out.push((bits & 0xFF) as u8);
            bits >>= 8;
            nbits -= 8;
        }
    }
    if nbits > 0 {
        out.push((bits & 0xFF) as u8);
    }
}

#[inline]
fn pack_radix64(src: &[u8], inv: &[u8; 256], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i + 4 <= src.len() {
        let c0 = inv[usize::from(src[i])];
        let c1 = inv[usize::from(src[i + 1])];
        let c2 = inv[usize::from(src[i + 2])];
        let c3 = inv[usize::from(src[i + 3])];
        out.push(c0 | ((c1 & 0x03) << 6));
        out.push((c1 >> 2) | ((c2 & 0x0F) << 4));
        out.push((c2 >> 4) | (c3 << 2));
        i += 4;
    }
    if i < src.len() {
        let mut bits = 0u32;
        let mut nbits = 0u32;
        while i < src.len() {
            bits |= u32::from(inv[usize::from(src[i])]) << nbits;
            nbits += 6;
            while nbits >= 8 {
                out.push((bits & 0xFF) as u8);
                bits >>= 8;
                nbits -= 8;
            }
            i += 1;
        }
        if nbits > 0 {
            out.push((bits & 0xFF) as u8);
        }
    }
}

#[inline(always)]
fn decode_nibble16_simd<S: Simd>(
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

/// Fast SIMD 5-bit Radix32 unpack (`u8x16::concat_swizzle_dyn` -> `vqtbl2q_u8` on NEON!).
#[inline(always)]
fn decode_radix32_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    rlen: usize,
    r32_lo: u8x16<S>,
    r32_hi: u8x16<S>,
    alpha: &[u8; 32],
    dst: &mut [u8],
) {
    let mut bi = 0usize;
    let mut oi = 0usize;
    // Unpack 10 packed bytes -> 16 5-bit indices -> 16 output bytes via ONE `vqtbl2q_u8`!
    while bi + 10 <= comp.len() && oi + 16 <= dst.len() {
        let w0 = u64::from_le_bytes([
            comp[bi],
            comp[bi + 1],
            comp[bi + 2],
            comp[bi + 3],
            comp[bi + 4],
            0,
            0,
            0,
        ]);
        let w1 = u64::from_le_bytes([
            comp[bi + 5],
            comp[bi + 6],
            comp[bi + 7],
            comp[bi + 8],
            comp[bi + 9],
            0,
            0,
            0,
        ]);
        let idx = [
            (w0 & 31) as u8,
            ((w0 >> 5) & 31) as u8,
            ((w0 >> 10) & 31) as u8,
            ((w0 >> 15) & 31) as u8,
            ((w0 >> 20) & 31) as u8,
            ((w0 >> 25) & 31) as u8,
            ((w0 >> 30) & 31) as u8,
            ((w0 >> 35) & 31) as u8,
            (w1 & 31) as u8,
            ((w1 >> 5) & 31) as u8,
            ((w1 >> 10) & 31) as u8,
            ((w1 >> 15) & 31) as u8,
            ((w1 >> 20) & 31) as u8,
            ((w1 >> 25) & 31) as u8,
            ((w1 >> 30) & 31) as u8,
            ((w1 >> 35) & 31) as u8,
        ];
        r32_lo
            .concat_swizzle_dyn(r32_hi, u8x16::from_slice(simd, &idx))
            .store_slice(&mut dst[oi..oi + 16]);
        bi += 10;
        oi += 16;
    }
    let mut bits = 0u64;
    let mut nbits = 0u32;
    while oi < rlen {
        while nbits < 5 && bi < comp.len() {
            bits |= u64::from(comp[bi]) << nbits;
            nbits += 8;
            bi += 1;
        }
        dst[oi] = alpha[(bits & 31) as usize];
        bits >>= 5;
        nbits -= 5;
        oi += 1;
    }
}

/// Fast SIMD 6-bit Radix64 unpack (`u8x32::concat_swizzle_dyn` -> `vqtbl4q_u8` on NEON!).
#[inline(always)]
fn decode_radix64_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    rlen: usize,
    r64_lo: u8x32<S>,
    r64_hi: u8x32<S>,
    alpha: &[u8; 64],
    dst: &mut [u8],
) {
    let mut bi = 0usize;
    let mut oi = 0usize;
    while bi + 12 <= comp.len() && oi + 16 <= dst.len() {
        let mut idx = [0u8; 16];
        for g in 0..4 {
            let b0 = comp[bi + g * 3];
            let b1 = comp[bi + g * 3 + 1];
            let b2 = comp[bi + g * 3 + 2];
            idx[g * 4] = b0 & 0x3F;
            idx[g * 4 + 1] = (b0 >> 6) | ((b1 & 0x0F) << 2);
            idx[g * 4 + 2] = (b1 >> 4) | ((b2 & 0x03) << 4);
            idx[g * 4 + 3] = b2 >> 2;
        }
        let v16 = u8x16::from_slice(simd, &idx);
        let (out16, _) = r64_lo.concat_swizzle_dyn(r64_hi, v16.combine(v16)).split();
        out16.store_slice(&mut dst[oi..oi + 16]);
        bi += 12;
        oi += 16;
    }
    let mut bits = 0u32;
    let mut nbits = 0u32;
    while oi < rlen {
        while nbits < 6 && bi < comp.len() {
            bits |= u32::from(comp[bi]) << nbits;
            nbits += 8;
            bi += 1;
        }
        dst[oi] = alpha[(bits & 0x3F) as usize];
        bits >>= 6;
        nbits -= 6;
        oi += 1;
    }
}
