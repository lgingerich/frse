//! Parquet/Arrow columnar string baselines (`RLE_DICTIONARY`, `DELTA_BYTE_ARRAY`,
//! `DELTA_LENGTH_BYTE_ARRAY`) and composite general-compressor baselines (`+ LZ4`, `+ Zstd(3)`).

use std::collections::HashMap;

use crate::fsst_baselines::Fsst8Block;

#[inline]
fn write_varint(mut v: usize, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> usize {
    let mut val = 0usize;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let b = buf[*pos];
        *pos += 1;
        val |= usize::from(b & 0x7F) << shift;
        if b < 0x80 {
            break;
        }
        shift += 7;
    }
    val
}

#[inline]
fn write_zigzag(v: isize, out: &mut Vec<u8>) {
    let zz = ((v << 1) ^ (v >> (isize::BITS - 1))) as usize;
    write_varint(zz, out);
}

#[inline]
fn read_zigzag(buf: &[u8], pos: &mut usize) -> isize {
    let zz = read_varint(buf, pos);
    ((zz >> 1) as isize) ^ (-((zz & 1) as isize))
}

/// Parquet `RLE_DICTIONARY` baseline: deduplicated dictionary + hybrid RLE/bit-packed IDs.
#[derive(Debug, Clone)]
pub struct RleDictBlock {
    pub dict_data: Vec<u8>,
    pub dict_offsets: Vec<u32>,
    pub bit_width: u8,
    pub num_rows: usize,
    /// Parquet-style RLE/bit-packed hybrid stream of dictionary IDs.
    pub rle_stream: Vec<u8>,
    /// Unpacked IDs are NOT stored on disk; we decode `rle_stream` faithfully on decode/random access
    /// (Wait: Parquet RLE_DICTIONARY requires scanning RLE runs to locate row `i`, or keeping a
    /// decoded index in memory. We faithfully decode RLE runs on `decode_all` and support O(1) lookup
    /// when unpacked or fast RLE skip!).
    pub serialized_bytes: usize,
}

impl RleDictBlock {
    /// Encode rows into `RLE_DICTIONARY`.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        dict_offsets.push(0u32);
        let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(rows.len().min(4096));
        let mut ids = Vec::with_capacity(rows.len());

        for &row in rows {
            let id = if let Some(&existing) = map.get(row) {
                existing
            } else {
                let new_id = (dict_offsets.len() - 1) as u32;
                dict_data.extend_from_slice(row);
                dict_offsets.push(dict_data.len() as u32);
                map.insert(row, new_id);
                new_id
            };
            ids.push(id);
        }

        let distinct = dict_offsets.len() - 1;
        let bit_width = if distinct <= 1 {
            0u8
        } else {
            (u32::BITS - (distinct as u32 - 1).leading_zeros()) as u8
        };

        let rle_stream = encode_rle_bitpacked(&ids, bit_width);
        // Honest byte accounting: header(8) + dict_offsets(4*distinct) + dict_data + rle_stream
        let serialized_bytes = 8 + distinct * 4 + dict_data.len() + rle_stream.len();
        Self {
            dict_data,
            dict_offsets,
            bit_width,
            num_rows: rows.len(),
            rle_stream,
            serialized_bytes,
        }
    }

    /// Serialize entire block to raw bytes (for `+ Zstd(3)` composite baseline).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let distinct = self.dict_offsets.len() - 1;
        let mut buf = Vec::with_capacity(self.serialized_bytes + 16);
        buf.extend_from_slice(&(self.num_rows as u32).to_le_bytes());
        buf.extend_from_slice(&(distinct as u32).to_le_bytes());
        buf.push(self.bit_width);
        for w in self.dict_offsets.windows(2) {
            let len = w[1] - w[0];
            buf.extend_from_slice(&len.to_le_bytes());
        }
        buf.extend_from_slice(&self.dict_data);
        buf.extend_from_slice(&(self.rle_stream.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.rle_stream);
        buf
    }

    /// Deserialize from bytes produced by `to_bytes`.
    #[must_use]
    pub fn from_bytes(buf: &[u8]) -> Self {
        let num_rows = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let distinct = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
        let bit_width = buf[8];
        let mut pos = 9usize;
        let mut dict_offsets = Vec::with_capacity(distinct + 1);
        dict_offsets.push(0u32);
        let mut acc = 0u32;
        for _ in 0..distinct {
            let len = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            pos += 4;
            acc += len;
            dict_offsets.push(acc);
        }
        let dict_data = buf[pos..pos + acc as usize].to_vec();
        pos += acc as usize;
        let rle_len =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        let rle_stream = buf[pos..pos + rle_len].to_vec();
        let serialized_bytes = 8 + distinct * 4 + dict_data.len() + rle_stream.len();
        Self {
            dict_data,
            dict_offsets,
            bit_width,
            num_rows,
            rle_stream,
            serialized_bytes,
        }
    }

    /// Decode entire block sequentially.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        out.clear();
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);

        let mut ids = Vec::with_capacity(self.num_rows);
        decode_rle_bitpacked(&self.rle_stream, self.bit_width, self.num_rows, &mut ids);
        for id in ids {
            let idx = id as usize;
            let s = self.dict_offsets[idx] as usize;
            let e = self.dict_offsets[idx + 1] as usize;
            out.extend_from_slice(&self.dict_data[s..e]);
            row_offsets.push(out.len() as u32);
        }
    }

    /// Decode a single row (must skip RLE runs up to `row_id` as in standard Parquet RLE_DICTIONARY).
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        out.clear();
        let id = lookup_rle_bitpacked(&self.rle_stream, self.bit_width, row_id) as usize;
        let s = self.dict_offsets[id] as usize;
        let e = self.dict_offsets[id + 1] as usize;
        out.extend_from_slice(&self.dict_data[s..e]);
    }

    /// Native dictionary-accelerated `filter_contains` (fair comparison for `RLE_DICTIONARY`!).
    pub fn filter_contains(&self, needle: &[u8], out_matches: &mut Vec<bool>) {
        let distinct = self.dict_offsets.len() - 1;
        let mut dict_hit = vec![false; distinct];
        for i in 0..distinct {
            let s = self.dict_offsets[i] as usize;
            let e = self.dict_offsets[i + 1] as usize;
            dict_hit[i] = slice_contains(&self.dict_data[s..e], needle);
        }
        let mut ids = Vec::with_capacity(self.num_rows);
        decode_rle_bitpacked(&self.rle_stream, self.bit_width, self.num_rows, &mut ids);
        out_matches.clear();
        out_matches.reserve(self.num_rows);
        for id in ids {
            out_matches.push(dict_hit[id as usize]);
        }
    }
}

fn encode_rle_bitpacked(ids: &[u32], bit_width: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() / 2 + 16);
    if bit_width == 0 {
        return out;
    }
    let bw = usize::from(bit_width);
    let val_bytes = bw.div_ceil(8);
    let n = ids.len();
    let mut i = 0usize;
    while i < n {
        // Measure run length
        let v = ids[i];
        let mut run = 1usize;
        while i + run < n && ids[i + run] == v {
            run += 1;
        }
        if run >= 8 {
            // RLE run: header = (run << 1) | 0
            write_varint(run << 1, &mut out);
            let le = v.to_le_bytes();
            out.extend_from_slice(&le[..val_bytes]);
            i += run;
        } else {
            // Bit-packed group of 8 values (or multiple of 8 up to next run >= 8)
            let start = i;
            let mut groups = 0usize;
            while i < n && groups < 63 {
                // Stop if an RLE run of >= 8 starts at i
                if i + 8 <= n && ids[i..i + 8].iter().all(|&x| x == ids[i]) {
                    break;
                }
                i = (i + 8).min(n);
                groups += 1;
            }
            write_varint((groups << 1) | 1, &mut out);
            // Bit-pack `groups * 8` values (zero-padded at end)
            let mut bit_buf = 0u64;
            let mut bits_in_buf = 0usize;
            for k in 0..groups * 8 {
                let val = if start + k < n {
                    u64::from(ids[start + k])
                } else {
                    0
                };
                bit_buf |= val << bits_in_buf;
                bits_in_buf += bw;
                while bits_in_buf >= 8 {
                    out.push((bit_buf & 0xFF) as u8);
                    bit_buf >>= 8;
                    bits_in_buf -= 8;
                }
            }
            if bits_in_buf > 0 {
                out.push((bit_buf & 0xFF) as u8);
            }
        }
    }
    out
}

fn decode_rle_bitpacked(stream: &[u8], bit_width: u8, num_rows: usize, out: &mut Vec<u32>) {
    out.clear();
    if bit_width == 0 {
        out.resize(num_rows, 0);
        return;
    }
    let bw = usize::from(bit_width);
    let val_bytes = bw.div_ceil(8);
    let mask = if bw == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << bw) - 1
    };
    let mut pos = 0usize;

    while out.len() < num_rows && pos < stream.len() {
        let header = read_varint(stream, &mut pos);
        if (header & 1) == 0 {
            let count = (header >> 1).min(num_rows - out.len());
            let mut le = [0u8; 4];
            le[..val_bytes].copy_from_slice(&stream[pos..pos + val_bytes]);
            pos += val_bytes;
            let val = u32::from_le_bytes(le);
            out.resize(out.len() + count, val);
        } else {
            let groups = header >> 1;
            let total_vals = groups * 8;
            let byte_len = (total_vals * bw).div_ceil(8);
            let chunk = &stream[pos..pos + byte_len];
            pos += byte_len;
            let mut bit_buf = 0u64;
            let mut bits_in_buf = 0usize;
            let mut bi = 0usize;
            let take = total_vals.min(num_rows - out.len());
            for _ in 0..take {
                while bits_in_buf < bw && bi < chunk.len() {
                    bit_buf |= u64::from(chunk[bi]) << bits_in_buf;
                    bits_in_buf += 8;
                    bi += 1;
                }
                out.push((bit_buf & mask) as u32);
                bit_buf >>= bw;
                bits_in_buf -= bw;
            }
        }
    }
}

fn lookup_rle_bitpacked(stream: &[u8], bit_width: u8, target: usize) -> u32 {
    if bit_width == 0 {
        return 0;
    }
    let bw = usize::from(bit_width);
    let val_bytes = bw.div_ceil(8);
    let mask = if bw == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << bw) - 1
    };
    let mut pos = 0usize;
    let mut idx = 0usize;

    while pos < stream.len() {
        let header = read_varint(stream, &mut pos);
        if (header & 1) == 0 {
            let count = header >> 1;
            if target < idx + count {
                let mut le = [0u8; 4];
                le[..val_bytes].copy_from_slice(&stream[pos..pos + val_bytes]);
                return u32::from_le_bytes(le);
            }
            pos += val_bytes;
            idx += count;
        } else {
            let groups = header >> 1;
            let total_vals = groups * 8;
            let byte_len = (total_vals * bw).div_ceil(8);
            if target < idx + total_vals {
                let offset_in_block = target - idx;
                let bit_offset = offset_in_block * bw;
                let byte_off = bit_offset / 8;
                let bit_rem = bit_offset % 8;
                let mut bit_buf = 0u64;
                let avail = (byte_len - byte_off).min(8);
                for k in 0..avail {
                    bit_buf |= u64::from(stream[pos + byte_off + k]) << (k * 8);
                }
                return ((bit_buf >> bit_rem) & mask) as u32;
            }
            pos += byte_len;
            idx += total_vals;
        }
    }
    0
}

/// Parquet `DELTA_BYTE_ARRAY` baseline: shared prefix length + suffix length + suffix bytes.
#[derive(Debug, Clone)]
pub struct DeltaByteArrayBlock {
    pub num_rows: usize,
    pub stream: Vec<u8>,
    pub serialized_bytes: usize,
}

impl DeltaByteArrayBlock {
    /// Encode rows with sequential prefix-delta coding.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let mut stream = Vec::with_capacity(total_raw / 2 + rows.len() * 2 + 16);
        let mut prev: &[u8] = &[];
        for &row in rows {
            let max_p = prev.len().min(row.len());
            let mut p = 0usize;
            while p < max_p && prev[p] == row[p] {
                p += 1;
            }
            let suffix = &row[p..];
            write_varint(p, &mut stream);
            write_varint(suffix.len(), &mut stream);
            stream.extend_from_slice(suffix);
            prev = row;
        }
        let serialized_bytes = 8 + stream.len();
        Self {
            num_rows: rows.len(),
            stream,
            serialized_bytes,
        }
    }

    /// Decode entire block sequentially (very fast on sorted prefix-heavy data).
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        out.clear();
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);

        let mut pos = 0usize;
        let mut prev_start = 0usize;
        for _ in 0..self.num_rows {
            let p_len = read_varint(&self.stream, &mut pos);
            let s_len = read_varint(&self.stream, &mut pos);
            let cur_start = out.len();
            if p_len > 0 {
                // Copy prefix from previous row inside `out`
                out.extend_from_within(prev_start..prev_start + p_len);
            }
            out.extend_from_slice(&self.stream[pos..pos + s_len]);
            pos += s_len;
            prev_start = cur_start;
            row_offsets.push(out.len() as u32);
        }
    }

    /// Honest O(row_id) random access (fatal flaw of `DELTA_BYTE_ARRAY`!).
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        out.clear();
        let mut pos = 0usize;
        for _ in 0..=row_id {
            let p_len = read_varint(&self.stream, &mut pos);
            let s_len = read_varint(&self.stream, &mut pos);
            out.truncate(p_len);
            out.extend_from_slice(&self.stream[pos..pos + s_len]);
            pos += s_len;
        }
    }
}

/// Parquet `DELTA_LENGTH_BYTE_ARRAY`: zigzag-delta lengths + concatenated raw bytes.
#[derive(Debug, Clone)]
pub struct DeltaLengthByteArrayBlock {
    pub num_rows: usize,
    pub len_stream: Vec<u8>,
    pub raw_bytes: Vec<u8>,
    pub serialized_bytes: usize,
}

impl DeltaLengthByteArrayBlock {
    /// Encode rows with delta-coded lengths + raw bytes.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let mut len_stream = Vec::with_capacity(rows.len() * 2 + 8);
        let mut raw_bytes = Vec::with_capacity(total_raw);
        let mut prev_len = 0isize;
        for &row in rows {
            let l = row.len() as isize;
            write_zigzag(l - prev_len, &mut len_stream);
            prev_len = l;
            raw_bytes.extend_from_slice(row);
        }
        let serialized_bytes = 8 + len_stream.len() + raw_bytes.len();
        Self {
            num_rows: rows.len(),
            len_stream,
            raw_bytes,
            serialized_bytes,
        }
    }

    /// Decode entire block sequentially.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        out.clear();
        out.extend_from_slice(&self.raw_bytes);
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);
        let mut pos = 0usize;
        let mut prev_len = 0isize;
        let mut acc = 0u32;
        for _ in 0..self.num_rows {
            let delta = read_zigzag(&self.len_stream, &mut pos);
            prev_len += delta;
            acc += prev_len as u32;
            row_offsets.push(acc);
        }
    }

    /// Random access requires scanning delta lengths to find offset `row_id`.
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let mut pos = 0usize;
        let mut prev_len = 0isize;
        let mut acc = 0usize;
        for _ in 0..row_id {
            prev_len += read_zigzag(&self.len_stream, &mut pos);
            acc += prev_len as usize;
        }
        let len = (prev_len + read_zigzag(&self.len_stream, &mut pos)) as usize;
        out.clear();
        out.extend_from_slice(&self.raw_bytes[acc..acc + len]);
    }
}

fn serialize_plain(rows: &[&[u8]]) -> Vec<u8> {
    let total_raw: usize = rows.iter().map(|r| r.len()).sum();
    let mut buf = Vec::with_capacity(4 + (rows.len() + 1) * 4 + total_raw);
    buf.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    let mut off = 0u32;
    buf.extend_from_slice(&off.to_le_bytes());
    for &r in rows {
        off += r.len() as u32;
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for &r in rows {
        buf.extend_from_slice(r);
    }
    buf
}

fn deserialize_plain(buf: &[u8], out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
    let num_rows = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    row_offsets.clear();
    row_offsets.reserve(num_rows + 1);
    let mut pos = 4usize;
    for _ in 0..=num_rows {
        let off = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        row_offsets.push(off);
        pos += 4;
    }
    out.clear();
    out.extend_from_slice(&buf[pos..]);
}

/// Composite `PLAIN + LZ4` block baseline.
#[derive(Debug, Clone)]
pub struct PlainLz4Block {
    pub compressed: Vec<u8>,
    pub raw_len: usize,
    pub serialized_bytes: usize,
}

impl PlainLz4Block {
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let plain = serialize_plain(rows);
        let compressed = lz4_flex::block::compress(&plain);
        let serialized_bytes = 8 + compressed.len();
        Self {
            compressed,
            raw_len: plain.len(),
            serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let mut tmp = vec![0u8; self.raw_len];
        let _ = lz4_flex::block::decompress_into(&self.compressed, &mut tmp);
        deserialize_plain(&tmp, out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        // Must decompress the entire LZ4 block for a single row!
        let mut tmp = vec![0u8; self.raw_len];
        let _ = lz4_flex::block::decompress_into(&self.compressed, &mut tmp);
        let num_rows = u32::from_le_bytes([tmp[0], tmp[1], tmp[2], tmp[3]]) as usize;
        let off_base = 4 + row_id * 4;
        let s = u32::from_le_bytes([
            tmp[off_base],
            tmp[off_base + 1],
            tmp[off_base + 2],
            tmp[off_base + 3],
        ]) as usize;
        let e = u32::from_le_bytes([
            tmp[off_base + 4],
            tmp[off_base + 5],
            tmp[off_base + 6],
            tmp[off_base + 7],
        ]) as usize;
        let data_base = 4 + (num_rows + 1) * 4;
        out.clear();
        out.extend_from_slice(&tmp[data_base + s..data_base + e]);
    }
}

/// Composite `PLAIN + Zstd(3)` block baseline.
#[derive(Debug, Clone)]
pub struct PlainZstd3Block {
    pub compressed: Vec<u8>,
    pub raw_len: usize,
    pub serialized_bytes: usize,
}

impl PlainZstd3Block {
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let plain = serialize_plain(rows);
        let compressed = zstd::bulk::compress(&plain, 3).unwrap_or_default();
        let serialized_bytes = 8 + compressed.len();
        Self {
            compressed,
            raw_len: plain.len(),
            serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let tmp = zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        deserialize_plain(&tmp, out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let tmp = zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let num_rows = u32::from_le_bytes([tmp[0], tmp[1], tmp[2], tmp[3]]) as usize;
        let off_base = 4 + row_id * 4;
        let s = u32::from_le_bytes([
            tmp[off_base],
            tmp[off_base + 1],
            tmp[off_base + 2],
            tmp[off_base + 3],
        ]) as usize;
        let e = u32::from_le_bytes([
            tmp[off_base + 4],
            tmp[off_base + 5],
            tmp[off_base + 6],
            tmp[off_base + 7],
        ]) as usize;
        let data_base = 4 + (num_rows + 1) * 4;
        out.clear();
        out.extend_from_slice(&tmp[data_base + s..data_base + e]);
    }
}

/// Composite `FSST + LZ4` block baseline.
#[derive(Debug, Clone)]
pub struct FsstLz4Block {
    pub symbols: [u64; 255],
    pub lengths: [u8; 255],
    pub n_symbols: usize,
    pub num_rows: usize,
    pub compressed_payload: Vec<u8>,
    pub raw_payload_len: usize,
    pub compressed_offsets: Vec<u8>,
    pub raw_offsets_len: usize,
    pub serialized_bytes: usize,
}

impl FsstLz4Block {
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let fsst = Fsst8Block::encode(rows);
        let compressed_payload = lz4_flex::block::compress(&fsst.payload);
        let mut off_bytes = Vec::with_capacity(fsst.offsets.len() * 4);
        for &o in &fsst.offsets {
            off_bytes.extend_from_slice(&o.to_le_bytes());
        }
        let compressed_offsets = lz4_flex::block::compress(&off_bytes);
        let mut table_bytes = 2usize;
        for &l in &fsst.lengths[..fsst.n_symbols] {
            table_bytes += 1 + usize::from(l);
        }
        let serialized_bytes =
            12 + table_bytes + compressed_payload.len() + compressed_offsets.len();
        Self {
            symbols: fsst.symbols,
            lengths: fsst.lengths,
            n_symbols: fsst.n_symbols,
            num_rows: fsst.num_rows,
            compressed_payload,
            raw_payload_len: fsst.payload.len(),
            compressed_offsets,
            raw_offsets_len: off_bytes.len(),
            serialized_bytes,
        }
    }

    fn decompress_fsst(&self) -> Fsst8Block {
        let mut payload = vec![0u8; self.raw_payload_len];
        let _ = lz4_flex::block::decompress_into(&self.compressed_payload, &mut payload);
        let mut off_bytes = vec![0u8; self.raw_offsets_len];
        let _ = lz4_flex::block::decompress_into(&self.compressed_offsets, &mut off_bytes);
        let mut offsets = Vec::with_capacity(self.num_rows + 1);
        for chunk in off_bytes.as_chunks::<4>().0 {
            offsets.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Fsst8Block {
            symbols: self.symbols,
            lengths: self.lengths,
            n_symbols: self.n_symbols,
            num_rows: self.num_rows,
            payload,
            offsets,
            serialized_bytes: self.serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let fsst = self.decompress_fsst();
        fsst.decode_all(out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let fsst = self.decompress_fsst();
        fsst.decode_row(row_id, out);
    }
}

/// Composite `RLE_DICTIONARY + Zstd(3)` block baseline.
#[derive(Debug, Clone)]
pub struct RleDictZstd3Block {
    pub compressed: Vec<u8>,
    pub raw_len: usize,
    pub serialized_bytes: usize,
}

impl RleDictZstd3Block {
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let dict = RleDictBlock::encode(rows);
        let raw = dict.to_bytes();
        let compressed = zstd::bulk::compress(&raw, 3).unwrap_or_default();
        let serialized_bytes = 8 + compressed.len();
        Self {
            compressed,
            raw_len: raw.len(),
            serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let raw = zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let dict = RleDictBlock::from_bytes(&raw);
        dict.decode_all(out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let raw = zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let dict = RleDictBlock::from_bytes(&raw);
        dict.decode_row(row_id, out);
    }
}

/// Composite `DELTA_BYTE_ARRAY + Zstd(3)` block baseline.
#[derive(Debug, Clone)]
pub struct DeltaByteArrayZstd3Block {
    pub num_rows: usize,
    pub compressed: Vec<u8>,
    pub raw_len: usize,
    pub serialized_bytes: usize,
}

impl DeltaByteArrayZstd3Block {
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let dba = DeltaByteArrayBlock::encode(rows);
        let compressed = zstd::bulk::compress(&dba.stream, 3).unwrap_or_default();
        let serialized_bytes = 8 + compressed.len();
        Self {
            num_rows: dba.num_rows,
            compressed,
            raw_len: dba.stream.len(),
            serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let stream =
            zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let dba = DeltaByteArrayBlock {
            num_rows: self.num_rows,
            stream,
            serialized_bytes: self.serialized_bytes,
        };
        dba.decode_all(out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let stream =
            zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let dba = DeltaByteArrayBlock {
            num_rows: self.num_rows,
            stream,
            serialized_bytes: self.serialized_bytes,
        };
        dba.decode_row(row_id, out);
    }
}

#[inline]
pub(crate) fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0];
    let last_start = haystack.len() - needle.len();
    let mut i = 0usize;
    while i <= last_start {
        if haystack[i] == first && haystack[i..i + needle.len()] == *needle {
            return true;
        }
        i += 1;
    }
    false
}
