//! Faithful `OnPair` (4K dict) and `OnPair16` (64K dict) baselines following the OnPair paper (2508.02280).

use std::collections::HashMap;

/// Serialized OnPair / OnPair16 block.
#[derive(Debug, Clone)]
pub struct OnPairBlock {
    /// Flat dictionary string buffer (padded by 16 bytes for fast copies).
    pub dict_bytes: Vec<u8>,
    /// Start offset in `dict_bytes` for each token id.
    pub dict_offsets: Vec<u32>,
    /// Length in bytes for each token id (1..=16).
    pub dict_lens: Vec<u8>,
    pub num_rows: usize,
    /// 16-bit token ID stream for all rows.
    pub codes: Vec<u16>,
    /// Code start index per row (`num_rows + 1` entries).
    pub row_code_offsets: Vec<u32>,
    /// Exact serialized bytes (header + dict + offsets + 2 * codes.len()).
    pub serialized_bytes: usize,
}

impl OnPairBlock {
    /// Train and encode with OnPair using a dictionary cap (`max_dict`: 4096 for OnPair, 65535 for OnPair16).
    #[must_use]
    pub fn encode(rows: &[&[u8]], max_dict: usize) -> Self {
        let cap = max_dict.clamp(256, 65535);
        let mut dict_bytes = Vec::with_capacity(cap * 6 + 32);
        let mut dict_offsets = Vec::with_capacity(cap);
        let mut dict_lens = Vec::with_capacity(cap);

        // Pre-populate 0..256 single-byte literals
        for b in 0u16..256 {
            dict_offsets.push(dict_bytes.len() as u32);
            dict_bytes.push(b as u8);
            dict_lens.push(1);
        }

        let mut exact: HashMap<Vec<u8>, u16> = HashMap::with_capacity(cap);
        let mut by_first2: Vec<Vec<(u8, u16)>> = vec![Vec::new(); 65536];

        // Strided sampling across the entire block (fair for sorted blocks!) up to 128 KB
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let stride = (total_raw / (128 * 1024)).max(1);
        let mut sample_rows = Vec::with_capacity(rows.len() / stride + 1);
        for (idx, &row) in rows.iter().enumerate() {
            if idx % stride == 0 {
                sample_rows.push(row);
            }
        }
        if sample_rows.is_empty() {
            sample_rows.extend_from_slice(rows);
        }

        // Two online pair-merging training epochs
        let mut pair_counts: HashMap<(u16, u16), u16> = HashMap::with_capacity(16384);
        let mut row_tokens: Vec<u16> = Vec::with_capacity(256);

        for epoch in 0..2 {
            let threshold = if epoch == 0 { 3u16 } else { 2u16 };
            for &row in &sample_rows {
                if dict_lens.len() >= cap {
                    break;
                }
                encode_row_greedy(row, &dict_bytes, &dict_offsets, &by_first2, &mut row_tokens);
                for win in row_tokens.windows(2) {
                    if dict_lens.len() >= cap {
                        break;
                    }
                    let pair = (win[0], win[1]);
                    let l0 = usize::from(dict_lens[usize::from(pair.0)]);
                    let l1 = usize::from(dict_lens[usize::from(pair.1)]);
                    if l0 + l1 > 16 {
                        continue;
                    }
                    let cnt = pair_counts.entry(pair).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if *cnt == threshold {
                        let o0 = dict_offsets[usize::from(pair.0)] as usize;
                        let o1 = dict_offsets[usize::from(pair.1)] as usize;
                        let mut merged = Vec::with_capacity(l0 + l1);
                        merged.extend_from_slice(&dict_bytes[o0..o0 + l0]);
                        merged.extend_from_slice(&dict_bytes[o1..o1 + l1]);
                        if let std::collections::hash_map::Entry::Vacant(e) = exact.entry(merged) {
                            let new_id = dict_lens.len() as u16;
                            let off = dict_bytes.len() as u32;
                            dict_bytes.extend_from_slice(e.key());
                            dict_offsets.push(off);
                            dict_lens.push((l0 + l1) as u8);
                            let f2 = (usize::from(e.key()[0]) << 8) | usize::from(e.key()[1]);
                            let bucket = &mut by_first2[f2];
                            bucket.push(((l0 + l1) as u8, new_id));
                            bucket.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                            e.insert(new_id);
                        }
                    }
                }
            }
            pair_counts.clear();
        }

        let raw_dict_payload = dict_bytes.len().saturating_sub(256);
        dict_bytes.resize(dict_bytes.len() + 16, 0);

        let mut codes = Vec::with_capacity(total_raw / 2 + 64);
        let mut row_code_offsets = Vec::with_capacity(rows.len() + 1);
        row_code_offsets.push(0);

        for &row in rows {
            encode_row_greedy(row, &dict_bytes, &dict_offsets, &by_first2, &mut row_tokens);
            codes.extend_from_slice(&row_tokens);
            row_code_offsets.push(codes.len() as u32);
        }

        let learned = dict_lens.len().saturating_sub(256);
        let dict_serialized = raw_dict_payload + learned;
        let serialized_bytes = 8 + dict_serialized + rows.len() * 4 + codes.len() * 2;

        Self {
            dict_bytes,
            dict_offsets,
            dict_lens,
            num_rows: rows.len(),
            codes,
            row_code_offsets,
            serialized_bytes,
        }
    }

    /// Decode entire block sequentially.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        out.clear();
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);

        out.resize(self.codes.len() * 16 + 16, 0);
        let mut pos = 0usize;
        for r in 0..self.num_rows {
            let s = self.row_code_offsets[r] as usize;
            let e = self.row_code_offsets[r + 1] as usize;
            for &code in &self.codes[s..e] {
                let idx = usize::from(code);
                let off = self.dict_offsets[idx] as usize;
                let len = usize::from(self.dict_lens[idx]);
                out[pos..pos + 16].copy_from_slice(&self.dict_bytes[off..off + 16]);
                pos += len;
            }
            row_offsets.push(pos as u32);
        }
        out.truncate(pos);
    }

    /// Decode a single row in O(|row_i|).
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let s = self.row_code_offsets[row_id] as usize;
        let e = self.row_code_offsets[row_id + 1] as usize;
        let n = e - s;
        out.clear();
        out.resize(n * 16 + 16, 0);
        let mut pos = 0usize;
        for &code in &self.codes[s..e] {
            let idx = usize::from(code);
            let off = self.dict_offsets[idx] as usize;
            let len = usize::from(self.dict_lens[idx]);
            out[pos..pos + 16].copy_from_slice(&self.dict_bytes[off..off + 16]);
            pos += len;
        }
        out.truncate(pos);
    }
}

#[inline]
fn encode_row_greedy(
    row: &[u8],
    dict_bytes: &[u8],
    dict_offsets: &[u32],
    by_first2: &[Vec<(u8, u16)>],
    out_tokens: &mut Vec<u16>,
) {
    out_tokens.clear();
    let n = row.len();
    let mut i = 0usize;
    while i < n {
        if i + 1 < n {
            let f2 = (usize::from(row[i]) << 8) | usize::from(row[i + 1]);
            let bucket = &by_first2[f2];
            let rem = n - i;
            let mut matched = None;
            for &(len_u8, id) in bucket {
                let len = usize::from(len_u8);
                if len <= rem {
                    let off = dict_offsets[usize::from(id)] as usize;
                    if dict_bytes[off..off + len] == row[i..i + len] {
                        matched = Some((len, id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                out_tokens.push(id);
                i += len;
                continue;
            }
        }
        out_tokens.push(u16::from(row[i]));
        i += 1;
    }
}
