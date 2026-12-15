//! Parquet/Arrow columnar string baselines (`RLE_DICTIONARY`, `DELTA_BYTE_ARRAY`,
//! `DELTA_LENGTH_BYTE_ARRAY`) and composite general-compressor baselines (`+ LZ4`, `+ Zstd(3)`).

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "reference codecs truncate and reinterpret on purpose (varint and zigzag bytes, \
              bit-unpacked ids, u32 length prefixes); checked conversions would add branches to \
              the baseline loops being timed"
)]

use std::collections::HashMap;

#[inline]
fn write_varint(mut value: usize, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value & 0x7F) as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> usize {
    let mut value = 0usize;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let byte = buf[*pos];
        *pos += 1;
        value |= usize::from(byte & 0x7F) << shift;
        if byte < 0x80 {
            break;
        }
        shift += 7;
    }
    value
}

#[inline]
fn write_zigzag(value: isize, out: &mut Vec<u8>) {
    let encoded = ((value << 1) ^ (value >> (isize::BITS - 1))) as usize;
    write_varint(encoded, out);
}

#[inline]
fn read_zigzag(buf: &[u8], pos: &mut usize) -> isize {
    let encoded = read_varint(buf, pos);
    ((encoded >> 1) as isize) ^ (-((encoded & 1) as isize))
}

/// Parquet `RLE_DICTIONARY` baseline: deduplicated dictionary + hybrid RLE/bit-packed IDs.
#[derive(Debug, Clone)]
pub struct RleDictBlock {
    pub dictionary_data: Vec<u8>,
    pub dictionary_offsets: Vec<u32>,
    pub bit_width: u8,
    pub num_rows: usize,
    /// Parquet-style RLE/bit-packed hybrid stream of dictionary IDs.
    pub rle_stream: Vec<u8>,
    /// Unpacked IDs are NOT stored on disk; we decode `rle_stream` faithfully on decode/random
    /// access (Parquet `RLE_DICTIONARY` requires scanning RLE runs to locate row `row_id`, or
    /// keeping a decoded index in memory; we decode RLE runs on `decode_all` and skip RLE runs on
    /// single-row lookup).
    pub serialized_bytes: usize,
}

impl RleDictBlock {
    /// Encode rows into `RLE_DICTIONARY`.
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let mut dictionary_data = Vec::new();
        let mut dictionary_offsets = Vec::new();
        dictionary_offsets.push(0u32);
        let mut dict_index: HashMap<&[u8], u32> = HashMap::with_capacity(rows.len().min(4096));
        let mut ids = Vec::with_capacity(rows.len());

        for &row in rows {
            let id = if let Some(&existing) = dict_index.get(row) {
                existing
            } else {
                let new_id = (dictionary_offsets.len() - 1) as u32;
                dictionary_data.extend_from_slice(row);
                dictionary_offsets.push(dictionary_data.len() as u32);
                dict_index.insert(row, new_id);
                new_id
            };
            ids.push(id);
        }

        let distinct = dictionary_offsets.len() - 1;
        let bit_width = if distinct <= 1 {
            0u8
        } else {
            (u32::BITS - (distinct as u32 - 1).leading_zeros()) as u8
        };

        let rle_stream = encode_rle_bitpacked(&ids, bit_width);
        // Honest byte accounting: header(8) + dictionary_offsets(4*distinct) + dictionary_data
        // + rle_stream.
        let serialized_bytes = 8 + distinct * 4 + dictionary_data.len() + rle_stream.len();
        Self {
            dictionary_data,
            dictionary_offsets,
            bit_width,
            num_rows: rows.len(),
            rle_stream,
            serialized_bytes,
        }
    }

    /// Serialize entire block to raw bytes (for `+ Zstd(3)` composite baseline).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let distinct = self.dictionary_offsets.len() - 1;
        let mut buf = Vec::with_capacity(self.serialized_bytes + 16);
        buf.extend_from_slice(&(self.num_rows as u32).to_le_bytes());
        buf.extend_from_slice(&(distinct as u32).to_le_bytes());
        buf.push(self.bit_width);
        for pair in self.dictionary_offsets.windows(2) {
            let len = pair[1] - pair[0];
            buf.extend_from_slice(&len.to_le_bytes());
        }
        buf.extend_from_slice(&self.dictionary_data);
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
        let mut dictionary_offsets = Vec::with_capacity(distinct + 1);
        dictionary_offsets.push(0u32);
        let mut total_bytes = 0u32;
        for _ in 0..distinct {
            let len = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            pos += 4;
            total_bytes += len;
            dictionary_offsets.push(total_bytes);
        }
        let dictionary_data = buf[pos..pos + total_bytes as usize].to_vec();
        pos += total_bytes as usize;
        let rle_len =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        let rle_stream = buf[pos..pos + rle_len].to_vec();
        let serialized_bytes = 8 + distinct * 4 + dictionary_data.len() + rle_stream.len();
        Self {
            dictionary_data,
            dictionary_offsets,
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
            let dict_idx = id as usize;
            let start = self.dictionary_offsets[dict_idx] as usize;
            let end = self.dictionary_offsets[dict_idx + 1] as usize;
            out.extend_from_slice(&self.dictionary_data[start..end]);
            row_offsets.push(out.len() as u32);
        }
    }

    /// Decode a single row (skips RLE runs up to `row_id` as in standard Parquet
    /// `RLE_DICTIONARY`).
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        out.clear();
        let dict_idx = lookup_rle_bitpacked(&self.rle_stream, self.bit_width, row_id) as usize;
        let start = self.dictionary_offsets[dict_idx] as usize;
        let end = self.dictionary_offsets[dict_idx + 1] as usize;
        out.extend_from_slice(&self.dictionary_data[start..end]);
    }
}

fn encode_rle_bitpacked(ids: &[u32], bit_width: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() / 2 + 16);
    if bit_width == 0 {
        return out;
    }
    let width = usize::from(bit_width);
    let value_bytes = width.div_ceil(8);
    let total_ids = ids.len();
    let mut idx = 0usize;
    while idx < total_ids {
        // Measure run length
        let value = ids[idx];
        let mut run_len = 1usize;
        while idx + run_len < total_ids && ids[idx + run_len] == value {
            run_len += 1;
        }
        if run_len >= 8 {
            // RLE run: header = (run_len << 1) | 0
            write_varint(run_len << 1, &mut out);
            let value_le = value.to_le_bytes();
            out.extend_from_slice(&value_le[..value_bytes]);
            idx += run_len;
        } else {
            // Bit-packed group of 8 values (or multiple of 8 up to next run >= 8)
            let group_start = idx;
            let mut groups = 0usize;
            while idx < total_ids && groups < 63 {
                // Stop if an RLE run of >= 8 starts at idx
                if idx + 8 <= total_ids && ids[idx..idx + 8].iter().all(|&entry| entry == ids[idx])
                {
                    break;
                }
                idx = (idx + 8).min(total_ids);
                groups += 1;
            }
            write_varint((groups << 1) | 1, &mut out);
            // Bit-pack `groups * 8` values (zero-padded at end)
            let mut bit_buf = 0u64;
            let mut bits_in_buf = 0usize;
            for offset in 0..groups * 8 {
                let entry = if group_start + offset < total_ids {
                    u64::from(ids[group_start + offset])
                } else {
                    0
                };
                bit_buf |= entry << bits_in_buf;
                bits_in_buf += width;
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
    let width = usize::from(bit_width);
    let value_bytes = width.div_ceil(8);
    let mask = if width == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << width) - 1
    };
    let mut pos = 0usize;

    while out.len() < num_rows && pos < stream.len() {
        let header = read_varint(stream, &mut pos);
        if (header & 1) == 0 {
            let count = (header >> 1).min(num_rows - out.len());
            let mut value_le = [0u8; 4];
            value_le[..value_bytes].copy_from_slice(&stream[pos..pos + value_bytes]);
            pos += value_bytes;
            let value = u32::from_le_bytes(value_le);
            out.resize(out.len() + count, value);
        } else {
            let groups = header >> 1;
            let total_values = groups * 8;
            let byte_len = (total_values * width).div_ceil(8);
            let chunk = &stream[pos..pos + byte_len];
            pos += byte_len;
            let mut bit_buf = 0u64;
            let mut bits_in_buf = 0usize;
            let mut byte_idx = 0usize;
            let take = total_values.min(num_rows - out.len());
            for _ in 0..take {
                while bits_in_buf < width && byte_idx < chunk.len() {
                    bit_buf |= u64::from(chunk[byte_idx]) << bits_in_buf;
                    bits_in_buf += 8;
                    byte_idx += 1;
                }
                out.push((bit_buf & mask) as u32);
                bit_buf >>= width;
                bits_in_buf -= width;
            }
        }
    }
}

fn lookup_rle_bitpacked(stream: &[u8], bit_width: u8, target: usize) -> u32 {
    if bit_width == 0 {
        return 0;
    }
    let width = usize::from(bit_width);
    let value_bytes = width.div_ceil(8);
    let mask = if width == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << width) - 1
    };
    let mut pos = 0usize;
    let mut row_idx = 0usize;

    while pos < stream.len() {
        let header = read_varint(stream, &mut pos);
        if (header & 1) == 0 {
            let count = header >> 1;
            if target < row_idx + count {
                let mut value_le = [0u8; 4];
                value_le[..value_bytes].copy_from_slice(&stream[pos..pos + value_bytes]);
                return u32::from_le_bytes(value_le);
            }
            pos += value_bytes;
            row_idx += count;
        } else {
            let groups = header >> 1;
            let total_values = groups * 8;
            let byte_len = (total_values * width).div_ceil(8);
            if target < row_idx + total_values {
                let offset_in_block = target - row_idx;
                let bit_offset = offset_in_block * width;
                let byte_offset = bit_offset / 8;
                let bit_shift = bit_offset % 8;
                let mut bit_buf = 0u64;
                let available = (byte_len - byte_offset).min(8);
                for byte_idx in 0..available {
                    bit_buf |= u64::from(stream[pos + byte_offset + byte_idx]) << (byte_idx * 8);
                }
                return ((bit_buf >> bit_shift) & mask) as u32;
            }
            pos += byte_len;
            row_idx += total_values;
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
        let total_raw: usize = rows.iter().map(|row| row.len()).sum();
        let mut stream = Vec::with_capacity(total_raw / 2 + rows.len() * 2 + 16);
        let mut prev_row: &[u8] = &[];
        for &row in rows {
            let max_prefix = prev_row.len().min(row.len());
            let mut prefix_len = 0usize;
            while prefix_len < max_prefix && prev_row[prefix_len] == row[prefix_len] {
                prefix_len += 1;
            }
            let suffix = &row[prefix_len..];
            write_varint(prefix_len, &mut stream);
            write_varint(suffix.len(), &mut stream);
            stream.extend_from_slice(suffix);
            prev_row = row;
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
            let prefix_len = read_varint(&self.stream, &mut pos);
            let suffix_len = read_varint(&self.stream, &mut pos);
            let current_start = out.len();
            if prefix_len > 0 {
                // Copy prefix from previous row inside `out`
                out.extend_from_within(prev_start..prev_start + prefix_len);
            }
            out.extend_from_slice(&self.stream[pos..pos + suffix_len]);
            pos += suffix_len;
            prev_start = current_start;
            row_offsets.push(out.len() as u32);
        }
    }

    /// Honest O(row_id) random access (fatal flaw of `DELTA_BYTE_ARRAY`!).
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        out.clear();
        let mut pos = 0usize;
        for _ in 0..=row_id {
            let prefix_len = read_varint(&self.stream, &mut pos);
            let suffix_len = read_varint(&self.stream, &mut pos);
            out.truncate(prefix_len);
            out.extend_from_slice(&self.stream[pos..pos + suffix_len]);
            pos += suffix_len;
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
        let total_raw: usize = rows.iter().map(|row| row.len()).sum();
        let mut len_stream = Vec::with_capacity(rows.len() * 2 + 8);
        let mut raw_bytes = Vec::with_capacity(total_raw);
        let mut prev_len = 0isize;
        for &row in rows {
            let row_len = row.len() as isize;
            write_zigzag(row_len - prev_len, &mut len_stream);
            prev_len = row_len;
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
        let mut running_offset = 0u32;
        for _ in 0..self.num_rows {
            let delta = read_zigzag(&self.len_stream, &mut pos);
            prev_len += delta;
            running_offset += prev_len as u32;
            row_offsets.push(running_offset);
        }
    }

    /// Random access requires scanning delta lengths to find offset `row_id`.
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let mut pos = 0usize;
        let mut prev_len = 0isize;
        let mut running_offset = 0usize;
        for _ in 0..row_id {
            prev_len += read_zigzag(&self.len_stream, &mut pos);
            running_offset += prev_len as usize;
        }
        let len = (prev_len + read_zigzag(&self.len_stream, &mut pos)) as usize;
        out.clear();
        out.extend_from_slice(&self.raw_bytes[running_offset..running_offset + len]);
    }
}

fn serialize_plain(rows: &[&[u8]]) -> Vec<u8> {
    let total_raw: usize = rows.iter().map(|row| row.len()).sum();
    let mut buf = Vec::with_capacity(4 + (rows.len() + 1) * 4 + total_raw);
    buf.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    let mut offset = 0u32;
    buf.extend_from_slice(&offset.to_le_bytes());
    for &row in rows {
        offset += row.len() as u32;
        buf.extend_from_slice(&offset.to_le_bytes());
    }
    for &row in rows {
        buf.extend_from_slice(row);
    }
    buf
}

fn deserialize_plain(buf: &[u8], out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
    let num_rows = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    row_offsets.clear();
    row_offsets.reserve(num_rows + 1);
    let mut pos = 4usize;
    for _ in 0..=num_rows {
        let offset = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        row_offsets.push(offset);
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
        let mut decompressed = vec![0u8; self.raw_len];
        let _ = lz4_flex::block::decompress_into(&self.compressed, &mut decompressed);
        deserialize_plain(&decompressed, out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        // Must decompress the entire LZ4 block for a single row!
        let mut decompressed = vec![0u8; self.raw_len];
        let _ = lz4_flex::block::decompress_into(&self.compressed, &mut decompressed);
        let num_rows = u32::from_le_bytes([
            decompressed[0],
            decompressed[1],
            decompressed[2],
            decompressed[3],
        ]) as usize;
        let offset_base = 4 + row_id * 4;
        let start = u32::from_le_bytes([
            decompressed[offset_base],
            decompressed[offset_base + 1],
            decompressed[offset_base + 2],
            decompressed[offset_base + 3],
        ]) as usize;
        let end = u32::from_le_bytes([
            decompressed[offset_base + 4],
            decompressed[offset_base + 5],
            decompressed[offset_base + 6],
            decompressed[offset_base + 7],
        ]) as usize;
        let data_base = 4 + (num_rows + 1) * 4;
        out.clear();
        out.extend_from_slice(&decompressed[data_base + start..data_base + end]);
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
        let decompressed =
            zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        deserialize_plain(&decompressed, out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let decompressed =
            zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let num_rows = u32::from_le_bytes([
            decompressed[0],
            decompressed[1],
            decompressed[2],
            decompressed[3],
        ]) as usize;
        let offset_base = 4 + row_id * 4;
        let start = u32::from_le_bytes([
            decompressed[offset_base],
            decompressed[offset_base + 1],
            decompressed[offset_base + 2],
            decompressed[offset_base + 3],
        ]) as usize;
        let end = u32::from_le_bytes([
            decompressed[offset_base + 4],
            decompressed[offset_base + 5],
            decompressed[offset_base + 6],
            decompressed[offset_base + 7],
        ]) as usize;
        let data_base = 4 + (num_rows + 1) * 4;
        out.clear();
        out.extend_from_slice(&decompressed[data_base + start..data_base + end]);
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
        let delta_block = DeltaByteArrayBlock::encode(rows);
        let compressed = zstd::bulk::compress(&delta_block.stream, 3).unwrap_or_default();
        let serialized_bytes = 8 + compressed.len();
        Self {
            num_rows: delta_block.num_rows,
            compressed,
            raw_len: delta_block.stream.len(),
            serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let stream =
            zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let delta_block = DeltaByteArrayBlock {
            num_rows: self.num_rows,
            stream,
            serialized_bytes: self.serialized_bytes,
        };
        delta_block.decode_all(out, row_offsets);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let stream =
            zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let delta_block = DeltaByteArrayBlock {
            num_rows: self.num_rows,
            stream,
            serialized_bytes: self.serialized_bytes,
        };
        delta_block.decode_row(row_id, out);
    }
}

/// Composite `DELTA_LENGTH_BYTE_ARRAY + Zstd(3)` block baseline (Parquet v2 default string page).
#[derive(Debug, Clone)]
pub struct DeltaLengthByteArrayZstd3Block {
    pub num_rows: usize,
    pub compressed: Vec<u8>,
    pub raw_len: usize,
    pub serialized_bytes: usize,
}

impl DeltaLengthByteArrayZstd3Block {
    #[must_use]
    pub fn encode(rows: &[&[u8]]) -> Self {
        let delta_block = DeltaLengthByteArrayBlock::encode(rows);
        let mut raw =
            Vec::with_capacity(4 + delta_block.len_stream.len() + delta_block.raw_bytes.len());
        raw.extend_from_slice(&(delta_block.len_stream.len() as u32).to_le_bytes());
        raw.extend_from_slice(&delta_block.len_stream);
        raw.extend_from_slice(&delta_block.raw_bytes);
        let compressed = zstd::bulk::compress(&raw, 3).unwrap_or_default();
        let serialized_bytes = 8 + compressed.len();
        Self {
            num_rows: delta_block.num_rows,
            compressed,
            raw_len: raw.len(),
            serialized_bytes,
        }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let raw = zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let len_stream_bytes = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let len_stream = &raw[4..4 + len_stream_bytes];
        let payload = &raw[4 + len_stream_bytes..];
        out.clear();
        out.extend_from_slice(payload);
        row_offsets.clear();
        row_offsets.reserve(self.num_rows + 1);
        row_offsets.push(0);
        let mut pos = 0usize;
        let mut prev_len = 0isize;
        let mut running_offset = 0u32;
        for _ in 0..self.num_rows {
            let delta = read_zigzag(len_stream, &mut pos);
            prev_len += delta;
            running_offset += prev_len as u32;
            row_offsets.push(running_offset);
        }
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let raw = zstd::bulk::decompress(&self.compressed, self.raw_len + 64).unwrap_or_default();
        let len_stream_bytes = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let len_stream = &raw[4..4 + len_stream_bytes];
        let payload = &raw[4 + len_stream_bytes..];
        let mut pos = 0usize;
        let mut prev_len = 0isize;
        let mut running_offset = 0usize;
        for _ in 0..row_id {
            prev_len += read_zigzag(len_stream, &mut pos);
            running_offset += prev_len as usize;
        }
        let len = (prev_len + read_zigzag(len_stream, &mut pos)) as usize;
        out.clear();
        out.extend_from_slice(&payload[running_offset..running_offset + len]);
    }
}

/// Multi-page `DELTA_LENGTH_BYTE_ARRAY + Zstd(3) CDict` baseline: trains one shared 32 KiB Zstd
/// dictionary across a column's pages and compresses every page against it (amortizing dictionary
/// bytes across all pages in the column).
#[cfg_attr(
    not(feature = "ablation"),
    expect(dead_code, reason = "used by oracle and shared-dict benchmarks")
)]
pub struct ZstdCDictColumn {
    /// Total serialized bytes across all pages plus the one shared dictionary.
    pub total_serialized_bytes: usize,
}

#[cfg_attr(
    not(feature = "ablation"),
    expect(dead_code, reason = "used by oracle and shared-dict benchmarks")
)]
impl ZstdCDictColumn {
    /// Encode all pages of a column using a shared trained Zstd dictionary (`max_dict_bytes`
    /// defaults to 32 KiB when enough sample bytes exist; falls back to standalone Zstd3 when
    /// training is not beneficial or there is only 1 page).
    #[must_use]
    pub fn encode_pages(page_rows: &[&[&[u8]]]) -> Self {
        let mut raw_pages: Vec<Vec<u8>> = Vec::with_capacity(page_rows.len());
        for &rows in page_rows {
            let delta_block = DeltaLengthByteArrayBlock::encode(rows);
            let mut raw =
                Vec::with_capacity(4 + delta_block.len_stream.len() + delta_block.raw_bytes.len());
            raw.extend_from_slice(&(delta_block.len_stream.len() as u32).to_le_bytes());
            raw.extend_from_slice(&delta_block.len_stream);
            raw.extend_from_slice(&delta_block.raw_bytes);
            raw_pages.push(raw);
        }

        // Train a shared dictionary when there are >= 2 pages and enough sample slices.
        let dict = if page_rows.len() >= 2 {
            let mut samples: Vec<&[u8]> = Vec::new();
            let mut sample_bytes = 0usize;
            for raw in &raw_pages {
                // Slice into <= 4 KiB training samples for zstd's fastcover trainer.
                for chunk in raw.chunks(4096) {
                    if chunk.len() >= 16 {
                        samples.push(chunk);
                        sample_bytes += chunk.len();
                        if sample_bytes >= 512 * 1024 {
                            break;
                        }
                    }
                }
                if sample_bytes >= 512 * 1024 {
                    break;
                }
            }
            let target_dict = (sample_bytes / 12).clamp(2048, 32 * 1024);
            if samples.len() >= 8 && sample_bytes >= target_dict * 4 {
                zstd::dict::from_samples(&samples, target_dict).unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let mut payload_total = 0usize;
        if let Ok(mut comp) = if dict.is_empty() {
            Err(std::io::Error::other("no dict"))
        } else {
            zstd::bulk::Compressor::with_dictionary(3, &dict)
        } {
            for raw in &raw_pages {
                let compressed = comp.compress(raw).unwrap_or_default();
                payload_total += 8 + compressed.len();
            }
            Self {
                total_serialized_bytes: dict.len() + payload_total,
            }
        } else {
            for raw in &raw_pages {
                let compressed = zstd::bulk::compress(raw, 3).unwrap_or_default();
                payload_total += 8 + compressed.len();
            }
            Self {
                total_serialized_bytes: payload_total,
            }
        }
    }
}
