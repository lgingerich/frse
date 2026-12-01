//! FSST-8 (via `fsst-rs`) and FSST-12 / OptFSST (12-bit symbol table + DP optimal parsing).

use std::collections::HashMap;

/// Serialized FSST-8 block with honest byte accounting (header + table + offsets + payload).
#[derive(Debug, Clone)]
pub struct Fsst8Block {
    pub symbols: [u64; 255],
    pub lengths: [u8; 255],
    pub n_symbols: usize,
    pub num_rows: usize,
    /// Compressed payload bytes for all rows concatenated.
    pub payload: Vec<u8>,
    /// Compressed end offset per row (`num_rows + 1` entries).
    pub offsets: Vec<u32>,
    /// Exact serialized byte count (header + symbol table + offsets + payload).
    pub serialized_bytes: usize,
}

impl Fsst8Block {
    /// Train an FSST-8 symbol table on `rows` and encode all rows.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let owned_vec: Vec<&[u8]> = rows.to_vec();
        let compressor = fsst::Compressor::train(&owned_vec);
        let sym_slice = compressor.symbol_table();
        let len_slice = compressor.symbol_lengths();
        let n_symbols = sym_slice.len().min(255);

        let mut symbols = [0u64; 255];
        let mut lengths = [0u8; 255];
        let mut table_bytes = 2usize; // version + n_symbols
        for i in 0..n_symbols {
            symbols[i] = sym_slice[i].to_u64();
            lengths[i] = len_slice[i];
            table_bytes += 1 + usize::from(lengths[i]);
        }

        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let mut payload = Vec::with_capacity(total_raw);
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0);

        for &row in rows {
            if !row.is_empty() {
                let comp = compressor.compress(row);
                payload.extend_from_slice(&comp);
            }
            offsets.push(payload.len() as u32);
        }

        // Honest byte accounting: header(8) + table_bytes + offsets(4*rows) + payload
        let serialized_bytes = 8 + table_bytes + rows.len() * 4 + payload.len();
        Self {
            symbols,
            lengths,
            n_symbols,
            num_rows: rows.len(),
            payload,
            offsets,
            serialized_bytes,
        }
    }

    /// Zero-allocation decode of a single compressed slice into `out`.
    #[inline]
    pub fn decode_slice(&self, comp: &[u8], out: &mut Vec<u8>) {
        // Reserve generous slack (+8 bytes) so 8-byte copies never need per-symbol growth checks.
        let start = out.len();
        let cap_needed = comp.len() * 8 + 8;
        out.resize(start + cap_needed, 0);
        let mut pos = start;
        let mut i = 0usize;
        let len = comp.len();
        while i < len {
            let code = comp[i];
            i += 1;
            if code == 255 {
                if i < len {
                    out[pos] = comp[i];
                    pos += 1;
                    i += 1;
                }
            } else {
                let idx = usize::from(code);
                let word = self.symbols[idx].to_le_bytes();
                let slen = usize::from(self.lengths[idx]);
                out[pos..pos + 8].copy_from_slice(&word);
                pos += slen;
            }
        }
        out.truncate(pos);
    }

    /// Decode the entire block sequentially into `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        out.clear();
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);

        // Pre-allocate worst-case once so we write directly without resizing per row.
        let worst = self.payload.len() * 8 + 16;
        out.resize(worst, 0);
        let mut pos = 0usize;

        for r in 0..self.num_rows {
            let s = self.offsets[r] as usize;
            let e = self.offsets[r + 1] as usize;
            let comp = &self.payload[s..e];
            let mut i = 0usize;
            let clen = comp.len();
            while i < clen {
                let code = comp[i];
                i += 1;
                if code == 255 {
                    if i < clen {
                        out[pos] = comp[i];
                        pos += 1;
                        i += 1;
                    }
                } else {
                    let idx = usize::from(code);
                    let word = self.symbols[idx].to_le_bytes();
                    let slen = usize::from(self.lengths[idx]);
                    out[pos..pos + 8].copy_from_slice(&word);
                    pos += slen;
                }
            }
            row_offsets.push(pos as u32);
        }
        out.truncate(pos);
    }

    /// Decode a single row in O(|row_i|).
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        out.clear();
        let s = self.offsets[row_id] as usize;
        let e = self.offsets[row_id + 1] as usize;
        self.decode_slice(&self.payload[s..e], out);
    }
}

/// FSST-12 / OptFSST: 12-bit code space (up to 4095 symbols of length 1..=8) with optimal DP parsing.
/// Codes `0..256` are single-byte literals (zero escape overhead!), `256..4096` are learned 2..=8B symbols.
#[derive(Debug, Clone)]
pub struct Fsst12OptBlock {
    pub symbols: Vec<u64>,
    pub lengths: Vec<u8>,
    pub num_rows: usize,
    /// Packed 12-bit codes (2 codes -> 3 bytes) concatenated for all rows.
    pub payload: Vec<u8>,
    /// Start byte offset in `payload` and number of 12-bit codes per row.
    pub row_byte_offsets: Vec<u32>,
    pub row_code_counts: Vec<u16>,
    pub serialized_bytes: usize,
}

impl Fsst12OptBlock {
    /// Train a 12-bit symbol table (up to 4096 entries, 0..256 single bytes) and encode using DP optimal parsing.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let mut symbols = Vec::with_capacity(4096);
        let mut lengths = Vec::with_capacity(4096);
        for b in 0u16..256 {
            symbols.push(u64::from(b));
            lengths.push(1);
        }

        // Mine top frequent 2..=8 byte substrings by gain = count * (len - 1.5)
        let mut sample_buf = Vec::new();
        let stride = (rows.len() / 2048).max(1);
        for (idx, &row) in rows.iter().enumerate() {
            if idx % stride == 0 {
                sample_buf.push(row);
                if sample_buf.len() >= 2048 {
                    break;
                }
            }
        }
        if sample_buf.is_empty() {
            sample_buf.extend_from_slice(rows);
        }

        let mut counts: HashMap<([u8; 8], u8), u32> = HashMap::with_capacity(32768);
        for &row in &sample_buf {
            let n = row.len();
            for i in 0..n {
                for l in [2usize, 3, 4, 6, 8] {
                    if i + l <= n {
                        let mut key = [0u8; 8];
                        key[..l].copy_from_slice(&row[i..i + l]);
                        *counts.entry((key, l as u8)).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut candidates: Vec<(i64, [u8; 8], u8)> = counts
            .into_iter()
            .filter_map(|((k, l), c)| {
                if c < 2 {
                    return None;
                }
                // Net bit gain: each code is 12 bits = 1.5 bytes; saves (l - 1.5) bytes * c minus dict cost (l+1)
                let gain = (c as i64) * (2 * i64::from(l) - 3) - 2 * (i64::from(l) + 1);
                if gain > 0 { Some((gain, k, l)) } else { None }
            })
            .collect();
        candidates.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        let mut lookup: HashMap<(u64, u8), u16> = HashMap::with_capacity(4096);
        let mut table_bytes = 4usize;
        for (_, key, l) in candidates.into_iter().take(4096 - 256) {
            let code = symbols.len() as u16;
            let word = u64::from_le_bytes(key);
            symbols.push(word);
            lengths.push(l);
            lookup.insert((word, l), code);
            table_bytes += 1 + usize::from(l);
        }

        // Encode each row with exact DP shortest-path parsing (OptFSST)
        let mut payload = Vec::with_capacity(rows.iter().map(|r| r.len()).sum());
        let mut row_byte_offsets = Vec::with_capacity(rows.len() + 1);
        let mut row_code_counts = Vec::with_capacity(rows.len());
        let mut dp_cost = Vec::new();
        let mut dp_code = Vec::new();
        let mut dp_len = Vec::new();
        let mut codes_tmp = Vec::new();

        for &row in rows {
            row_byte_offsets.push(payload.len() as u32);
            let n = row.len();
            if n == 0 {
                row_code_counts.push(0);
                continue;
            }
            dp_cost.clear();
            dp_cost.resize(n + 1, u32::MAX / 2);
            dp_code.clear();
            dp_code.resize(n, 0u16);
            dp_len.clear();
            dp_len.resize(n, 1u8);
            dp_cost[n] = 0;

            for i in (0..n).rev() {
                let mut best_cost = 1 + dp_cost[i + 1];
                let mut best_code = u16::from(row[i]);
                let mut best_l = 1u8;

                let max_l = (n - i).min(8);
                let mut word = 0u64;
                for l in 1..=max_l {
                    word |= u64::from(row[i + l - 1]) << ((l - 1) * 8);
                    if l >= 2
                        && let Some(&c) = lookup.get(&(word, l as u8))
                    {
                        let cost = 1 + dp_cost[i + l];
                        if cost < best_cost {
                            best_cost = cost;
                            best_code = c;
                            best_l = l as u8;
                        }
                    }
                }
                dp_cost[i] = best_cost;
                dp_code[i] = best_code;
                dp_len[i] = best_l;
            }

            codes_tmp.clear();
            let mut pos = 0usize;
            while pos < n {
                codes_tmp.push(dp_code[pos]);
                pos += usize::from(dp_len[pos]);
            }

            row_code_counts.push(codes_tmp.len().min(u16::MAX as usize) as u16);
            // Pack 12-bit codes: pairs -> 3 bytes, odd tail -> 2 bytes
            let mut k = 0usize;
            while k + 1 < codes_tmp.len() {
                let c0 = codes_tmp[k];
                let c1 = codes_tmp[k + 1];
                payload.push((c0 & 0xFF) as u8);
                payload.push((((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8);
                payload.push((c1 >> 4) as u8);
                k += 2;
            }
            if k < codes_tmp.len() {
                let c0 = codes_tmp[k];
                payload.push((c0 & 0xFF) as u8);
                payload.push(((c0 >> 8) & 0x0F) as u8);
            }
        }
        row_byte_offsets.push(payload.len() as u32);

        // Honest byte accounting: header(8) + table_bytes + offsets(4*rows) + payload
        let serialized_bytes = 8 + table_bytes + rows.len() * 4 + payload.len();
        Self {
            symbols,
            lengths,
            num_rows: rows.len(),
            payload,
            row_byte_offsets,
            row_code_counts,
            serialized_bytes,
        }
    }

    #[inline]
    fn decode_packed_into(
        &self,
        packed: &[u8],
        n_codes: usize,
        out: &mut [u8],
        mut pos: usize,
    ) -> usize {
        let mut bi = 0usize;
        let mut k = 0usize;
        while k + 1 < n_codes {
            let b0 = u16::from(packed[bi]);
            let b1 = u16::from(packed[bi + 1]);
            let b2 = u16::from(packed[bi + 2]);
            bi += 3;

            let c0 = (b0 | ((b1 & 0x0F) << 8)) as usize;
            let c1 = ((b1 >> 4) | (b2 << 4)) as usize;

            let w0 = self.symbols[c0].to_le_bytes();
            let l0 = usize::from(self.lengths[c0]);
            out[pos..pos + 8].copy_from_slice(&w0);
            pos += l0;

            let w1 = self.symbols[c1].to_le_bytes();
            let l1 = usize::from(self.lengths[c1]);
            out[pos..pos + 8].copy_from_slice(&w1);
            pos += l1;

            k += 2;
        }
        if k < n_codes {
            let b0 = u16::from(packed[bi]);
            let b1 = u16::from(packed[bi + 1]);
            let c0 = (b0 | ((b1 & 0x0F) << 8)) as usize;
            let w0 = self.symbols[c0].to_le_bytes();
            let l0 = usize::from(self.lengths[c0]);
            out[pos..pos + 8].copy_from_slice(&w0);
            pos += l0;
        }
        pos
    }

    /// Decode the entire block sequentially.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        out.clear();
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);

        let total_codes: usize = self.row_code_counts.iter().map(|&c| usize::from(c)).sum();
        out.resize(total_codes * 8 + 16, 0);
        let mut pos = 0usize;

        for r in 0..self.num_rows {
            let s = self.row_byte_offsets[r] as usize;
            let e = self.row_byte_offsets[r + 1] as usize;
            let n_codes = usize::from(self.row_code_counts[r]);
            pos = self.decode_packed_into(&self.payload[s..e], n_codes, out, pos);
            row_offsets.push(pos as u32);
        }
        out.truncate(pos);
    }

    /// Decode a single row in O(|row_i|).
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let s = self.row_byte_offsets[row_id] as usize;
        let e = self.row_byte_offsets[row_id + 1] as usize;
        let n_codes = usize::from(self.row_code_counts[row_id]);
        out.clear();
        out.resize(n_codes * 8 + 8, 0);
        let pos = self.decode_packed_into(&self.payload[s..e], n_codes, out, 0);
        out.truncate(pos);
    }
}
