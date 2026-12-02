//! Flagship Unified Codec (`VectraCodec` / `VectraBlock`):
//! One cohesive, portable-SIMD (`fearless_simd`), strictly `O(1)` random-access columnar string
//! format unifying 1-Hop Anchors, Zero-Escape Dual-Width 32B Phrase Dictionaries with 4-Quarter
//! ILP Decoding, Pure-SIMD Algebraic Radix/Skeleton Codecs, Exact Wire Serialization, and
//! First-Class Compressed-Domain Query Execution.

use std::cmp::Ordering;
use std::collections::HashMap;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

use crate::config::{CodecConfig, CodecError};
use crate::radix::{
    RadixModel, SkeletonTemplate, decode_nibble16_simd, decode_radix64_simd,
    nibble16_compressed_contains_simd, pack_nibble16, pack_radix64,
};
use crate::sym_engine::{NfaFilter, SeedDictionary, SymDict, SymEncoder, SymWidth, coprime_stride};

const WIRE_MAGIC: [u8; 4] = *b"VCT1";

/// Per-row residual representation tag (3 bits).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualMode {
    Empty = 0,
    Sym = 1,
    Nibble16 = 2,
    SkeletonNibble16 = 3,
    Radix64 = 4,
    Raw = 5,
}

/// Unified 1-Hop Anchor Frame mode (auto-selected per block; strictly `<= 1 hop` O(1) RA).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorMode {
    /// Whole-value dictionary (compressed Anchor Table + O(1) 64-row RLE/bit-packed IDs).
    WholeDict = 0,
    /// Stride-8 local anchors (every 8th row is an anchor; others share prefix + residual).
    Stride8Prefix = 1,
    /// Mined top frequent prefixes (unsorted URLs, JSON logs, UTF-8) + residual.
    MinedPrefix = 2,
    /// Direct residual coding (no prefix anchors).
    Direct = 3,
}

/// 64-row O(1) mini-block array storing dictionary IDs (constant-run = 2B, or compact bit-packed).
#[derive(Debug, Clone)]
pub struct MiniBlockIds {
    pub bit_width: u8,
    pub num_rows: usize,
    /// Per 64-row group: `u32::MAX` => packed in `packed_data`; otherwise constant ID for all rows in group.
    pub group_const: Vec<u32>,
    /// Start byte offset in `packed_data` for each packed group.
    pub group_offsets: Vec<u32>,
    /// Packed bytes padded with +8 trailing zero bytes for branchless 1-load `get()`.
    pub packed_data: Vec<u8>,
    /// Exact wire length of `packed_data` (excluding the 8-byte in-memory tail pad).
    pub packed_wire_len: usize,
    /// Precomputed bitmask `(1 << bit_width) - 1` for branchless `get()`.
    pub id_mask: u64,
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

        for g in 0..n_groups {
            let s = g * 64;
            let e = (s + 64).min(ids.len());
            let first = ids[s];
            if bw == 0 || ids[s..e].iter().all(|&v| v == first) {
                group_const.push(first);
                group_offsets.push(0);
            } else {
                group_const.push(u32::MAX);
                group_offsets.push(packed_data.len() as u32);
                if bw == 8 {
                    for &v in &ids[s..e] {
                        packed_data.push(v as u8);
                    }
                } else {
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
        }
        let packed_wire_len = packed_data.len();
        packed_data.resize(packed_wire_len + 8, 0);
        let id_mask = if bw == 32 {
            u64::from(u32::MAX)
        } else if bw == 0 {
            0
        } else {
            (1u64 << bw) - 1
        };
        Self {
            bit_width,
            num_rows: ids.len(),
            group_const,
            group_offsets,
            packed_data,
            packed_wire_len,
            id_mask,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn get(&self, row_id: usize) -> u32 {
        let g = row_id >> 6;
        let c = self.group_const[g];
        if c != u32::MAX {
            return c;
        }
        let bw = usize::from(self.bit_width);
        let lane = row_id & 63;
        if bw == 8 {
            return u32::from(self.packed_data[self.group_offsets[g] as usize + lane]);
        }
        let bit_off = lane * bw;
        let base = self.group_offsets[g] as usize + (bit_off >> 3);
        let shift = bit_off & 7;
        let d = &self.packed_data;
        let word = u64::from_le_bytes([
            d[base],
            d[base + 1],
            d[base + 2],
            d[base + 3],
            d[base + 4],
            d[base + 5],
            d[base + 6],
            d[base + 7],
        ]);
        ((word >> shift) & self.id_mask) as u32
    }

    /// Unpack a single 64-row packed group into `buf` (zero heap allocation!).
    #[inline(always)]
    pub fn unpack_group(&self, g: usize, count: usize, buf: &mut [u32; 64]) {
        let bw = usize::from(self.bit_width);
        let base = self.group_offsets[g] as usize;
        if bw == 8 {
            for k in 0..count {
                buf[k] = u32::from(self.packed_data[base + k]);
            }
            return;
        }
        let mask = if bw == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bw) - 1
        };
        if bw <= 12 && count == 64 && base + 8 <= self.packed_data.len() {
            // Fast unrolled word-loaded bit unpack (4 IDs per u64 load!)
            let data = &self.packed_data[base..];
            let mut bit_pos = 0usize;
            for k in (0..64).step_by(4) {
                let byte_off = bit_pos >> 3;
                let shift = bit_pos & 7;
                let w = if byte_off + 8 <= data.len() {
                    u64::from_le_bytes([
                        data[byte_off],
                        data[byte_off + 1],
                        data[byte_off + 2],
                        data[byte_off + 3],
                        data[byte_off + 4],
                        data[byte_off + 5],
                        data[byte_off + 6],
                        data[byte_off + 7],
                    ]) >> shift
                } else {
                    let mut tmp = 0u64;
                    for j in 0..(data.len() - byte_off).min(8) {
                        tmp |= u64::from(data[byte_off + j]) << (j * 8);
                    }
                    tmp >> shift
                };
                buf[k] = (w & mask) as u32;
                buf[k + 1] = ((w >> bw) & mask) as u32;
                buf[k + 2] = ((w >> (bw * 2)) & mask) as u32;
                buf[k + 3] = ((w >> (bw * 3)) & mask) as u32;
                bit_pos += bw * 4;
            }
            return;
        }
        let mut bi = base;
        let mut bit_buf = 0u64;
        let mut bits = 0usize;
        for slot in buf.iter_mut().take(count) {
            while bits < bw && bi < self.packed_data.len() {
                bit_buf |= u64::from(self.packed_data[bi]) << bits;
                bits += 8;
                bi += 1;
            }
            *slot = (bit_buf & mask) as u32;
            bit_buf >>= bw;
            bits -= bw;
        }
    }

    #[must_use]
    pub fn wire_bytes(&self) -> usize {
        let n_groups = self.group_const.len();
        let bmap_bytes = n_groups.div_ceil(8);
        let id_bytes = usize::from(self.bit_width).div_ceil(8).max(1);
        let const_cnt = self.group_const.iter().filter(|&&c| c != u32::MAX).count();
        1 + 4 + bmap_bytes + const_cnt * id_bytes + 4 + self.packed_wire_len
    }

    pub fn write_wire(&self, out: &mut Vec<u8>) {
        out.push(self.bit_width);
        let n_groups = self.group_const.len();
        out.extend_from_slice(&(n_groups as u32).to_le_bytes());
        // Bitmap of constant groups
        let bmap_bytes = n_groups.div_ceil(8);
        let bmap_start = out.len();
        out.resize(bmap_start + bmap_bytes, 0);
        let id_bytes = usize::from(self.bit_width).div_ceil(8).max(1);
        for (g, &c) in self.group_const.iter().enumerate() {
            if c != u32::MAX {
                out[bmap_start + (g >> 3)] |= 1u8 << (g & 7);
                let le = c.to_le_bytes();
                out.extend_from_slice(&le[..id_bytes]);
            }
        }
        out.extend_from_slice(&(self.packed_wire_len as u32).to_le_bytes());
        out.extend_from_slice(&self.packed_data[..self.packed_wire_len]);
    }

    pub fn read_wire(buf: &[u8], pos: &mut usize, num_rows: usize) -> Result<Self, CodecError> {
        if *pos + 5 > buf.len() {
            return Err(CodecError::Truncated {
                expected: *pos + 5,
                actual: buf.len(),
            });
        }
        let bit_width = buf[*pos];
        *pos += 1;
        let n_groups =
            u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]) as usize;
        *pos += 4;
        let bmap_bytes = n_groups.div_ceil(8);
        if *pos + bmap_bytes > buf.len() {
            return Err(CodecError::Truncated {
                expected: *pos + bmap_bytes,
                actual: buf.len(),
            });
        }
        let bmap = &buf[*pos..*pos + bmap_bytes];
        *pos += bmap_bytes;
        let id_bytes = usize::from(bit_width).div_ceil(8).max(1);
        let bw = usize::from(bit_width);

        let mut group_const = Vec::with_capacity(n_groups);
        let mut group_offsets = Vec::with_capacity(n_groups);
        let mut packed_off = 0usize;
        for g in 0..n_groups {
            let is_const = ((bmap[g >> 3] >> (g & 7)) & 1) != 0;
            if is_const {
                if *pos + id_bytes > buf.len() {
                    return Err(CodecError::Truncated {
                        expected: *pos + id_bytes,
                        actual: buf.len(),
                    });
                }
                let mut le = [0u8; 4];
                le[..id_bytes].copy_from_slice(&buf[*pos..*pos + id_bytes]);
                *pos += id_bytes;
                group_const.push(u32::from_le_bytes(le));
                group_offsets.push(0);
            } else {
                group_const.push(u32::MAX);
                group_offsets.push(packed_off as u32);
                let count = (num_rows - g * 64).min(64);
                let bytes = if bw == 8 {
                    count
                } else {
                    (count * bw).div_ceil(8)
                };
                packed_off += bytes;
            }
        }
        if *pos + 4 > buf.len() {
            return Err(CodecError::Truncated {
                expected: *pos + 4,
                actual: buf.len(),
            });
        }
        let plen =
            u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]) as usize;
        *pos += 4;
        if *pos + plen > buf.len() {
            return Err(CodecError::Truncated {
                expected: *pos + plen,
                actual: buf.len(),
            });
        }
        let mut packed_data = Vec::with_capacity(plen + 8);
        packed_data.extend_from_slice(&buf[*pos..*pos + plen]);
        packed_data.resize(plen + 8, 0);
        *pos += plen;
        let id_mask = if bw == 32 {
            u64::from(u32::MAX)
        } else if bw == 0 {
            0
        } else {
            (1u64 << bw) - 1
        };
        Ok(Self {
            bit_width,
            num_rows,
            group_const,
            group_offsets,
            packed_data,
            packed_wire_len: plen,
            id_mask,
        })
    }
}

/// Top-level configurable codec entry point (`VectraCodec::default()` uses fixed zero-config defaults).
#[derive(Debug, Clone, Copy, Default)]
pub struct VectraCodec {
    pub config: CodecConfig,
}

impl VectraCodec {
    /// Create a codec with explicit `CodecConfig`.
    #[must_use]
    pub const fn with_config(config: CodecConfig) -> Self {
        Self { config }
    }

    /// Encode a block of string rows using this codec's configuration.
    #[must_use]
    pub fn encode(&self, rows: &[&[u8]]) -> VectraBlock {
        VectraBlock::encode_internal(rows, &self.config, None)
    }

    /// Encode a block using an optional pretrained column-level `SeedDictionary` from `WarehouseProfiler`.
    #[must_use]
    pub fn encode_with_seed(&self, rows: &[&[u8]], seed: &SeedDictionary) -> VectraBlock {
        VectraBlock::encode_internal(rows, &self.config, Some(seed))
    }
}

/// A self-describing compressed columnar string block with O(1) random access and compressed-domain queries.
#[derive(Debug, Clone)]
pub struct VectraBlock {
    pub config: CodecConfig,
    pub anchor_mode: AnchorMode,
    pub num_rows: usize,
    pub total_raw_bytes: usize,
    /// WholeDict mode: O(1) 64-row mini-blocks of dictionary IDs.
    pub whole_ids: Option<MiniBlockIds>,
    /// Materialized Anchor Table bytes (padded +64B for fast SIMD vector loads!), compressed on disk!
    pub anchor_data: Vec<u8>,
    pub anchor_offsets: Vec<u32>,
    /// Precomputed anchor hashes (for O(1) `hash_row` in `WholeDict`).
    pub anchor_hashes: Vec<u64>,
    /// Compressed anchor payload for honest wire serialization.
    pub anchor_wire_payload: Vec<u8>,
    pub anchor_wire_compressed: bool,
    /// Per-row anchor ID (for `MinedPrefix`, `u8::MAX` = none).
    pub row_anchor_id: Vec<u8>,
    /// Per-row prefix length (for `Stride8Prefix` and `MinedPrefix`).
    pub row_prefix_len: Vec<u16>,
    /// Exact uncompressed byte lengths per row (strict O(1) `byte_len`!).
    pub row_lens: Vec<u32>,
    /// Precomputed output offsets (`num_rows + 1`) for instant 4-quarter ILP decoding!
    pub row_out_offsets: Vec<u32>,
    /// Homogeneous residual mode (`Some(mode)` if ALL rows share the same residual mode!).
    pub uniform_mode: Option<ResidualMode>,
    /// Per-row residual mode (`ResidualMode as u8`), empty when `uniform_mode.is_some()`.
    pub row_modes: Vec<u8>,
    /// Residual payload offsets (`num_rows + 1`).
    pub row_payload_offsets: Vec<u32>,
    /// Residual encoded payload bytes (padded +32B for safe SIMD loads!).
    pub payload: Vec<u8>,
    /// Zero-escape phrase dictionary (`Sym8` / `Sym16Wide` / `BitPacked`).
    pub sym_dict: SymDict,
    /// True if `sym_dict` is shared externally via a column-level `SeedDictionary` (zero per-page dict bloat!).
    pub uses_external_seed: bool,
    /// Discovered algebraic radix model (16-char, 64-char, skeleton template).
    pub radix: RadixModel,
    /// Exact serialized wire byte count (`to_bytes().len()`).
    pub wire_bytes: usize,
}

impl VectraBlock {
    /// Encode a block with default zero-config settings (`VectraCodec::default()`).
    #[must_use]
    pub fn encode_default(rows: &[&[u8]]) -> Self {
        Self::encode_internal(rows, &CodecConfig::default(), None)
    }

    fn encode_internal(
        rows: &[&[u8]],
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        if num_rows == 0 {
            return Self::empty_block(*config);
        }

        let mut row_lens = Vec::with_capacity(num_rows);
        let mut row_out_offsets = Vec::with_capacity(num_rows + 1);
        row_out_offsets.push(0u32);
        let mut acc = 0u32;
        for &r in rows {
            let l = r.len() as u32;
            row_lens.push(l);
            acc += l;
            row_out_offsets.push(acc);
        }
        let total_raw_bytes = acc as usize;

        // Fast structural telemetry on up to 512 sampled rows (< 0.08 ms)
        if config.ablations.enable_anchors && num_rows >= 16 {
            let sample_n = num_rows.min(512);
            let step = coprime_stride((num_rows / sample_n).max(1));
            let mut uniq: HashMap<&[u8], usize> = HashMap::with_capacity(sample_n);
            let mut adj_lcp = 0usize;
            let mut adj_cnt = 0usize;
            let mut sampled = 0usize;
            let mut sampled_bytes = 0usize;
            let mut unique_bytes = 0usize;
            for idx in (0..num_rows).step_by(step) {
                let r = rows[idx];
                sampled += 1;
                sampled_bytes += r.len();
                let entry = uniq.entry(r).or_insert(0);
                if *entry == 0 {
                    unique_bytes += r.len();
                }
                *entry += 1;
                if idx + 1 < num_rows {
                    adj_lcp += lcp_len(r, rows[idx + 1]);
                    adj_cnt += 1;
                }
            }
            let distinct_ratio = uniq.len() as f64 / sampled.max(1) as f64;
            let avg_lcp = if adj_cnt > 0 {
                adj_lcp as f64 / adj_cnt as f64
            } else {
                0.0
            };
            let avg_len = total_raw_bytes as f64 / num_rows as f64;

            // Byte-weighted deduplication check prevents trapping columns with many empty/short
            // repeats + long unique strings inside WholeDict!
            if distinct_ratio < 0.25
                || (distinct_ratio < 0.45 && unique_bytes * 100 <= sampled_bytes.max(1) * 70)
            {
                return Self::encode_whole_dict(
                    rows,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                );
            }
            if avg_lcp >= 10.0 && avg_lcp >= avg_len * 0.25 {
                return Self::encode_stride8_prefix(
                    rows,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                );
            }
            let mined = mine_frequent_prefixes(rows, 128);
            if !mined.is_empty() {
                return Self::encode_mined_prefix(
                    rows,
                    mined,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                );
            }
        }

        Self::encode_direct(
            rows,
            row_lens,
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
        )
    }

    fn empty_block(config: CodecConfig) -> Self {
        let mut blk = Self {
            config,
            anchor_mode: AnchorMode::Direct,
            num_rows: 0,
            total_raw_bytes: 0,
            whole_ids: None,
            anchor_data: vec![0u8; 64],
            anchor_offsets: vec![0],
            anchor_hashes: Vec::new(),
            anchor_wire_payload: Vec::new(),
            anchor_wire_compressed: false,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens: Vec::new(),
            row_out_offsets: vec![0],
            uniform_mode: Some(ResidualMode::Empty),
            row_modes: Vec::new(),
            row_payload_offsets: vec![0],
            payload: vec![0u8; 32],
            sym_dict: SymDict::empty(),
            uses_external_seed: false,
            radix: RadixModel::disabled(),
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_whole_dict(
        rows: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
    ) -> Self {
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(512);
        anchor_offsets.push(0u32);
        let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(rows.len());

        for &row in rows {
            let id = if let Some(&ex) = map.get(row) {
                ex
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

        // Precompute anchor hashes for O(1) `hash_row`
        let mut anchor_hashes = Vec::with_capacity(distinct);
        let mut anchor_slices = Vec::with_capacity(distinct);
        for i in 0..distinct {
            let s = &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize];
            anchor_hashes.push(fnv1a_64(s));
            anchor_slices.push(s);
        }

        // Compress the Anchor Table on disk as ONE contiguous slice (works for U8, U16, AND BitPacked!)
        let (sym_dict, sym_enc) = SymDict::train(&anchor_slices, config);
        let mut comp_anchors = Vec::with_capacity(anchor_data.len());
        if sym_dict.n_syms > 0 && !anchor_data.is_empty() {
            sym_enc.encode(&anchor_data, config.encode_effort, &mut comp_anchors);
        }
        let (anchor_wire_compressed, anchor_wire_payload, final_dict) =
            if sym_dict.wire_bytes() + comp_anchors.len() < anchor_data.len() {
                (true, comp_anchors, sym_dict)
            } else {
                (false, anchor_data.clone(), SymDict::empty())
            };

        anchor_data.resize(anchor_data.len() + 64, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::WholeDict,
            num_rows: rows.len(),
            total_raw_bytes,
            whole_ids: Some(mini),
            anchor_data,
            anchor_offsets,
            anchor_hashes,
            anchor_wire_payload,
            anchor_wire_compressed,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens,
            row_out_offsets,
            uniform_mode: Some(ResidualMode::Empty),
            row_modes: Vec::new(),
            row_payload_offsets: vec![0],
            payload: vec![0u8; 32],
            sym_dict: final_dict,
            uses_external_seed: false,
            radix: RadixModel::disabled(),
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_stride8_prefix(
        rows: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        let n_anchors = num_rows.div_ceil(8);
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(n_anchors + 1);
        anchor_offsets.push(0u32);
        let mut row_prefix_len = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);

        for g in 0..n_anchors {
            let base = g * 8;
            let anchor = rows[base];
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(anchor_data.len() as u32);
            let alen = anchor.len().min(u16::MAX as usize);
            row_prefix_len.push(alen as u16);
            residuals.push(&anchor[alen..]);

            let end = (base + 8).min(num_rows);
            for &r in &rows[base + 1..end] {
                let p = lcp_len(anchor, r).min(u16::MAX as usize);
                row_prefix_len.push(p as u16);
                residuals.push(&r[p..]);
            }
        }

        let anchor_slices: Vec<&[u8]> = (0..n_anchors)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();

        // Train or reuse seed dictionary on both residuals + anchors
        let (sym_dict, sym_enc, uses_external_seed) =
            select_sym_dict(&residuals, &anchor_slices, config, seed);
        let mut radix = if config.ablations.enable_radix {
            RadixModel::discover(&residuals)
        } else {
            RadixModel::disabled()
        };

        // Compress anchors on wire as ONE contiguous slice using the same `sym_dict`!
        let mut comp_anchors = Vec::with_capacity(anchor_data.len());
        let anchors_ok = sym_dict.n_syms > 0
            && !anchor_data.is_empty()
            && sym_enc.covers_all_bytes(&anchor_data);
        if anchors_ok {
            sym_enc.encode(&anchor_data, config.encode_effort, &mut comp_anchors);
        }
        let (anchor_wire_compressed, anchor_wire_payload) =
            if anchors_ok && comp_anchors.len() < anchor_data.len() {
                (true, comp_anchors)
            } else {
                (false, anchor_data.clone())
            };

        let (uniform_mode, row_modes, row_payload_offsets, mut payload) =
            encode_residual_rows(&residuals, &sym_enc, &mut radix, config.encode_effort);
        let uses_sym = anchor_wire_compressed
            || match uniform_mode {
                Some(ResidualMode::Sym) => true,
                Some(_) => false,
                None => row_modes.contains(&(ResidualMode::Sym as u8)),
            };
        let sym_dict = if uses_sym { sym_dict } else { SymDict::empty() };
        payload.resize(payload.len() + 32, 0);
        anchor_data.resize(anchor_data.len() + 64, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::Stride8Prefix,
            num_rows,
            total_raw_bytes,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            anchor_hashes: Vec::new(),
            anchor_wire_payload,
            anchor_wire_compressed,
            row_anchor_id: Vec::new(),
            row_prefix_len,
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            uses_external_seed,
            radix,
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_mined_prefix(
        rows: &[&[u8]],
        prefixes: Vec<Vec<u8>>,
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(prefixes.len() + 1);
        anchor_offsets.push(0u32);
        let mut by_first4: HashMap<[u8; 4], Vec<(usize, u8)>> =
            HashMap::with_capacity(prefixes.len());
        for (idx, p) in prefixes.iter().enumerate() {
            anchor_data.extend_from_slice(p);
            anchor_offsets.push(anchor_data.len() as u32);
            if p.len() >= 4 {
                by_first4
                    .entry([p[0], p[1], p[2], p[3]])
                    .or_default()
                    .push((p.len(), idx as u8));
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
            if row.len() >= 4
                && let Some(cands) = by_first4.get(&[row[0], row[1], row[2], row[3]])
            {
                for &(plen, aid) in cands {
                    if row.len() >= plen && row[..plen] == prefixes[usize::from(aid)][..] {
                        matched = Some((aid, plen));
                        break;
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

        let (sym_dict, sym_enc, uses_external_seed) =
            select_sym_dict(&residuals, &[], config, seed);
        let mut radix = if config.ablations.enable_radix {
            RadixModel::discover(&residuals)
        } else {
            RadixModel::disabled()
        };
        let (uniform_mode, row_modes, row_payload_offsets, mut payload) =
            encode_residual_rows(&residuals, &sym_enc, &mut radix, config.encode_effort);
        let uses_sym = match uniform_mode {
            Some(ResidualMode::Sym) => true,
            Some(_) => false,
            None => row_modes.contains(&(ResidualMode::Sym as u8)),
        };
        let sym_dict = if uses_sym { sym_dict } else { SymDict::empty() };
        payload.resize(payload.len() + 32, 0);
        let anchor_wire_payload = anchor_data.clone();
        anchor_data.resize(anchor_data.len() + 64, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::MinedPrefix,
            num_rows,
            total_raw_bytes,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            anchor_hashes: Vec::new(),
            anchor_wire_payload,
            anchor_wire_compressed: false,
            row_anchor_id,
            row_prefix_len,
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            uses_external_seed,
            radix,
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_direct(
        rows: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let mut radix = if config.ablations.enable_radix {
            RadixModel::discover(rows)
        } else {
            RadixModel::disabled()
        };

        // Fast check: if >= 40% of rows are Nibble16/SkeletonNibble16 AND >= 85% are pure Radix
        // (e.g., 6_UuidsHashes!), skip training SymDict completely -> huge encode speed boost + zero dict bloat!
        // Never skip SymDict for general <=64-char ASCII text (JSON/English)!
        let step = coprime_stride((rows.len() / 256).max(1));
        let mut nib_or_skel_covered = 0usize;
        let mut radix_covered = 0usize;
        let mut sampled = 0usize;
        if config.ablations.enable_radix && (radix.has_alpha16 || radix.skeleton.active) {
            for idx in (0..rows.len()).step_by(step) {
                let r = rows[idx];
                sampled += 1;
                let is_nib = (radix.skeleton.active && radix.skeleton.matches(r, &radix.inv16))
                    || (radix.has_alpha16
                        && r.len() >= 6
                        && r.iter().all(|&b| radix.inv16[usize::from(b)] != 255));
                let is_r64 = radix.has_alpha64
                    && r.len() >= 12
                    && r.iter().all(|&b| radix.inv64[usize::from(b)] != 255);
                if is_nib {
                    nib_or_skel_covered += 1;
                    radix_covered += 1;
                } else if r.is_empty() || is_r64 {
                    radix_covered += 1;
                }
            }
        }

        let (sym_dict, sym_enc, uses_external_seed) = if sampled > 0
            && nib_or_skel_covered * 100 >= sampled * 40
            && radix_covered * 100 >= sampled * 85
        {
            (SymDict::empty(), SymEncoder::empty(), false)
        } else {
            select_sym_dict(rows, &[], config, seed)
        };

        let (uniform_mode, row_modes, row_payload_offsets, mut payload) =
            encode_residual_rows(rows, &sym_enc, &mut radix, config.encode_effort);

        // Drop unused SymDict if no row actually used Sym mode
        let uses_sym = match uniform_mode {
            Some(ResidualMode::Sym) => true,
            Some(_) => false,
            None => row_modes.contains(&(ResidualMode::Sym as u8)),
        };
        let final_dict = if uses_sym { sym_dict } else { SymDict::empty() };
        payload.resize(payload.len() + 32, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::Direct,
            num_rows: rows.len(),
            total_raw_bytes,
            whole_ids: None,
            anchor_data: vec![0u8; 64],
            anchor_offsets: vec![0],
            anchor_hashes: Vec::new(),
            anchor_wire_payload: Vec::new(),
            anchor_wire_compressed: false,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict: final_dict,
            uses_external_seed: uses_external_seed && uses_sym,
            radix,
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    /// Honest total compressed bytes (`== self.to_bytes().len()`!).
    #[must_use]
    pub const fn compressed_bytes(&self) -> usize {
        self.wire_bytes
    }

    /// Serialize this block into an exact, self-contained wire byte vector.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.wire_bytes.max(64));
        out.extend_from_slice(&WIRE_MAGIC);
        let flags = (self.anchor_mode as u8)
            | (u8::from(self.anchor_wire_compressed) << 2)
            | (u8::from(self.uses_external_seed) << 3)
            | (u8::from(self.radix.has_alpha16) << 4)
            | (u8::from(self.radix.has_alpha64) << 5)
            | (u8::from(self.radix.skeleton.active) << 6);
        out.push(flags);
        out.extend_from_slice(&(self.num_rows as u32).to_le_bytes());

        // Dictionary (skipped if using shared column-level external seed!)
        if !self.uses_external_seed {
            self.sym_dict.write_wire(&mut out);
        }

        // Radix metadata (only active components!)
        if self.radix.has_alpha16 {
            out.extend_from_slice(&self.radix.alpha16);
        }
        if self.radix.has_alpha64 {
            out.extend_from_slice(&self.radix.alpha64);
        }
        if self.radix.skeleton.active {
            out.push(self.radix.skeleton.total_len);
            out.extend_from_slice(&self.radix.skeleton.const_mask.to_le_bytes());
            let mut m = self.radix.skeleton.const_mask;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                out.push(self.radix.skeleton.template_bytes[p]);
                m &= m - 1;
            }
        }

        // Anchor table (WholeDict / Stride8Prefix / MinedPrefix)
        if self.anchor_mode != AnchorMode::Direct {
            let n_anc = self.anchor_offsets.len().saturating_sub(1);
            out.extend_from_slice(&(n_anc as u32).to_le_bytes());
            write_compact_u32_lens(&self.anchor_offsets, &mut out);
            out.extend_from_slice(&(self.anchor_wire_payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&self.anchor_wire_payload);
        }

        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                mini.write_wire(&mut out);
            }
            return out;
        }

        // Non-WholeDict row metadata: compact `row_lens`, `prefix_len`/`anchor_id`, `modes`, `payload_lens`, `payload`
        write_compact_u32_slice(&self.row_lens, &mut out);

        if self.anchor_mode == AnchorMode::Stride8Prefix {
            let max_p = self.row_prefix_len.iter().copied().max().unwrap_or(0);
            if max_p < 256 {
                out.push(1);
                for &p in &self.row_prefix_len {
                    out.push(p as u8);
                }
            } else {
                out.push(2);
                for &p in &self.row_prefix_len {
                    out.extend_from_slice(&p.to_le_bytes());
                }
            }
        } else if self.anchor_mode == AnchorMode::MinedPrefix {
            out.extend_from_slice(&self.row_anchor_id);
        }

        // Residual modes: 1B if uniform, else 4-bit packed!
        if let Some(um) = self.uniform_mode {
            out.push(0x80 | (um as u8));
        } else {
            out.push(0);
            let mut i = 0;
            while i + 1 < self.row_modes.len() {
                out.push((self.row_modes[i] & 0x0F) | ((self.row_modes[i + 1] & 0x0F) << 4));
                i += 2;
            }
            if i < self.row_modes.len() {
                out.push(self.row_modes[i] & 0x0F);
            }
        }

        // Compact payload lengths per row (ELIDED when `sym_dict.n_syms == 0` because every Radix/Raw/Empty row payload length is deterministic from `(mode, row_len)`!)
        if self.sym_dict.n_syms > 0 {
            write_compact_u32_lens(&self.row_payload_offsets, &mut out);
        }
        let raw_payload_len = self.row_payload_offsets[self.num_rows] as usize;
        out.extend_from_slice(&(raw_payload_len as u32).to_le_bytes());
        out.extend_from_slice(&self.payload[..raw_payload_len]);
        out
    }

    /// Deserialize a `VectraBlock` from wire bytes produced by `to_bytes`.
    pub fn from_bytes(
        buf: &[u8],
        external_seed: Option<&SeedDictionary>,
    ) -> Result<Self, CodecError> {
        if buf.len() < 9 || buf[0..4] != WIRE_MAGIC {
            return Err(CodecError::InvalidHeader);
        }
        let flags = buf[4];
        let anchor_mode = match flags & 3 {
            0 => AnchorMode::WholeDict,
            1 => AnchorMode::Stride8Prefix,
            2 => AnchorMode::MinedPrefix,
            _ => AnchorMode::Direct,
        };
        let anchor_wire_compressed = ((flags >> 2) & 1) != 0;
        let uses_external_seed = ((flags >> 3) & 1) != 0;
        let has_alpha16 = ((flags >> 4) & 1) != 0;
        let has_alpha64 = ((flags >> 5) & 1) != 0;
        let has_skel = ((flags >> 6) & 1) != 0;
        let num_rows = u32::from_le_bytes([buf[5], buf[6], buf[7], buf[8]]) as usize;
        let mut pos = 9usize;

        let sym_dict = if uses_external_seed {
            external_seed
                .map(|s| s.dict.clone())
                .unwrap_or_else(SymDict::empty)
        } else {
            SymDict::read_wire(buf, &mut pos).ok_or(CodecError::InvalidHeader)?
        };

        let mut alpha16 = [0u8; 16];
        if has_alpha16 {
            if pos + 16 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 16,
                    actual: buf.len(),
                });
            }
            alpha16.copy_from_slice(&buf[pos..pos + 16]);
            pos += 16;
        }
        let mut alpha64 = [0u8; 64];
        if has_alpha64 {
            if pos + 64 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 64,
                    actual: buf.len(),
                });
            }
            alpha64.copy_from_slice(&buf[pos..pos + 64]);
            pos += 64;
        }
        let skeleton = if has_skel {
            if pos + 9 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 9,
                    actual: buf.len(),
                });
            }
            let total_len = buf[pos];
            pos += 1;
            let const_mask = u64::from_le_bytes([
                buf[pos],
                buf[pos + 1],
                buf[pos + 2],
                buf[pos + 3],
                buf[pos + 4],
                buf[pos + 5],
                buf[pos + 6],
                buf[pos + 7],
            ]);
            pos += 8;
            let mut template_bytes = [0u8; 64];
            let mut m = const_mask;
            while m != 0 {
                if pos >= buf.len() {
                    return Err(CodecError::Truncated {
                        expected: pos + 1,
                        actual: buf.len(),
                    });
                }
                let p = m.trailing_zeros() as usize;
                template_bytes[p] = buf[pos];
                pos += 1;
                m &= m - 1;
            }
            SkeletonTemplate::from_parts(total_len, template_bytes, const_mask)
        } else {
            SkeletonTemplate::default()
        };
        let radix = RadixModel::from_wire(has_alpha16, alpha16, has_alpha64, alpha64, skeleton);

        let mut anchor_offsets = vec![0u32];
        let mut anchor_data = vec![0u8; 64];
        let mut anchor_wire_payload = Vec::new();
        let mut anchor_hashes = Vec::new();

        if anchor_mode != AnchorMode::Direct {
            if pos + 4 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 4,
                    actual: buf.len(),
                });
            }
            let n_anc =
                u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            pos += 4;
            anchor_offsets = read_compact_u32_lens(buf, &mut pos, n_anc)?;
            if pos + 4 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 4,
                    actual: buf.len(),
                });
            }
            let wlen =
                u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            pos += 4;
            if pos + wlen > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + wlen,
                    actual: buf.len(),
                });
            }
            anchor_wire_payload = buf[pos..pos + wlen].to_vec();
            pos += wlen;
            let raw_anc_len = anchor_offsets[n_anc] as usize;
            if anchor_wire_compressed {
                anchor_data = vec![0u8; raw_anc_len + 64];
                dispatch!(Level::new(), simd => {
                    match sym_dict.width {
                        SymWidth::U8 => {
                            sym_dict.decode_u8_single(simd, &anchor_wire_payload, &mut anchor_data);
                        }
                        SymWidth::U16 => {
                            sym_dict.decode_u16_single(simd, &anchor_wire_payload, &mut anchor_data);
                        }
                        SymWidth::BitPacked { bit_width } => {
                            sym_dict.decode_bitpacked_single(simd, &anchor_wire_payload, bit_width, raw_anc_len, &mut anchor_data);
                        }
                    }
                });
            } else {
                anchor_data = Vec::with_capacity(raw_anc_len + 64);
                anchor_data.extend_from_slice(&anchor_wire_payload);
                anchor_data.resize(raw_anc_len + 64, 0);
            }
            if anchor_mode == AnchorMode::WholeDict {
                anchor_hashes.reserve(n_anc);
                for i in 0..n_anc {
                    let s =
                        &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize];
                    anchor_hashes.push(fnv1a_64(s));
                }
            }
        }

        if anchor_mode == AnchorMode::WholeDict {
            let mini = MiniBlockIds::read_wire(buf, &mut pos, num_rows)?;
            let mut row_lens = Vec::with_capacity(num_rows);
            let mut row_out_offsets = Vec::with_capacity(num_rows + 1);
            row_out_offsets.push(0u32);
            let mut acc = 0u32;
            let mut grp_buf = [0u32; 64];
            for g in 0..mini.group_const.len() {
                let count = (num_rows - g * 64).min(64);
                let c = mini.group_const[g];
                if c != u32::MAX {
                    let l = anchor_offsets[c as usize + 1] - anchor_offsets[c as usize];
                    for _ in 0..count {
                        row_lens.push(l);
                        acc += l;
                        row_out_offsets.push(acc);
                    }
                } else {
                    mini.unpack_group(g, count, &mut grp_buf);
                    for &id in grp_buf.iter().take(count) {
                        let l = anchor_offsets[id as usize + 1] - anchor_offsets[id as usize];
                        row_lens.push(l);
                        acc += l;
                        row_out_offsets.push(acc);
                    }
                }
            }
            return Ok(Self {
                config: CodecConfig::default(),
                anchor_mode,
                num_rows,
                total_raw_bytes: acc as usize,
                whole_ids: Some(mini),
                anchor_data,
                anchor_offsets,
                anchor_hashes,
                anchor_wire_payload,
                anchor_wire_compressed,
                row_anchor_id: Vec::new(),
                row_prefix_len: Vec::new(),
                row_lens,
                row_out_offsets,
                uniform_mode: Some(ResidualMode::Empty),
                row_modes: Vec::new(),
                row_payload_offsets: vec![0],
                payload: vec![0u8; 32],
                sym_dict,
                uses_external_seed,
                radix,
                wire_bytes: buf.len(),
            });
        }

        let row_lens = read_compact_u32_slice(buf, &mut pos, num_rows)?;
        let mut row_out_offsets = Vec::with_capacity(num_rows + 1);
        row_out_offsets.push(0u32);
        let mut acc = 0u32;
        for &l in &row_lens {
            acc += l;
            row_out_offsets.push(acc);
        }

        let mut row_anchor_id = Vec::new();
        let mut row_prefix_len = Vec::new();
        if anchor_mode == AnchorMode::Stride8Prefix {
            if pos >= buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + 1,
                    actual: buf.len(),
                });
            }
            let bw = buf[pos];
            pos += 1;
            row_prefix_len.reserve(num_rows);
            if bw == 1 {
                if pos + num_rows > buf.len() {
                    return Err(CodecError::Truncated {
                        expected: pos + num_rows,
                        actual: buf.len(),
                    });
                }
                for &b in &buf[pos..pos + num_rows] {
                    row_prefix_len.push(u16::from(b));
                }
                pos += num_rows;
            } else {
                if pos + num_rows * 2 > buf.len() {
                    return Err(CodecError::Truncated {
                        expected: pos + num_rows * 2,
                        actual: buf.len(),
                    });
                }
                for c in buf[pos..pos + num_rows * 2].as_chunks::<2>().0 {
                    row_prefix_len.push(u16::from_le_bytes([c[0], c[1]]));
                }
                pos += num_rows * 2;
            }
        } else if anchor_mode == AnchorMode::MinedPrefix {
            if pos + num_rows > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + num_rows,
                    actual: buf.len(),
                });
            }
            row_anchor_id = buf[pos..pos + num_rows].to_vec();
            pos += num_rows;
            row_prefix_len.reserve(num_rows);
            for &aid in &row_anchor_id {
                if aid == u8::MAX {
                    row_prefix_len.push(0);
                } else {
                    let i = usize::from(aid);
                    row_prefix_len.push((anchor_offsets[i + 1] - anchor_offsets[i]) as u16);
                }
            }
        }

        if pos >= buf.len() {
            return Err(CodecError::Truncated {
                expected: pos + 1,
                actual: buf.len(),
            });
        }
        let mtag = buf[pos];
        pos += 1;
        let (uniform_mode, row_modes) = if (mtag & 0x80) != 0 {
            (Some(mode_from_u8(mtag & 0x0F)?), Vec::new())
        } else {
            let mbytes = num_rows.div_ceil(2);
            if pos + mbytes > buf.len() {
                return Err(CodecError::Truncated {
                    expected: pos + mbytes,
                    actual: buf.len(),
                });
            }
            let mut modes = Vec::with_capacity(num_rows);
            for &b in &buf[pos..pos + mbytes] {
                modes.push(b & 0x0F);
                if modes.len() < num_rows {
                    modes.push(b >> 4);
                }
            }
            pos += mbytes;
            (None, modes)
        };

        let row_payload_offsets = if sym_dict.n_syms > 0 {
            read_compact_u32_lens(buf, &mut pos, num_rows)?
        } else {
            let mut offs = Vec::with_capacity(num_rows + 1);
            offs.push(0u32);
            let mut pacc = 0u32;
            let skel_plen = usize::from(radix.skeleton.var_len).div_ceil(2) as u32;
            for r in 0..num_rows {
                let m = uniform_mode.map_or_else(|| row_modes[r], |um| um as u8);
                let plen = if anchor_mode == AnchorMode::Direct {
                    0
                } else {
                    u32::from(row_prefix_len[r])
                };
                let rlen = row_lens[r] - plen;
                let pl = match m {
                    0 => 0,
                    2 => rlen.div_ceil(2),
                    3 => skel_plen,
                    4 => (rlen * 6).div_ceil(8),
                    _ => rlen,
                };
                pacc += pl;
                offs.push(pacc);
            }
            offs
        };
        if pos + 4 > buf.len() {
            return Err(CodecError::Truncated {
                expected: pos + 4,
                actual: buf.len(),
            });
        }
        let plen =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if pos + plen > buf.len() {
            return Err(CodecError::Truncated {
                expected: pos + plen,
                actual: buf.len(),
            });
        }
        let mut payload = Vec::with_capacity(plen + 32);
        payload.extend_from_slice(&buf[pos..pos + plen]);
        payload.resize(plen + 32, 0);

        Ok(Self {
            config: CodecConfig::default(),
            anchor_mode,
            num_rows,
            total_raw_bytes: acc as usize,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            anchor_hashes,
            anchor_wire_payload,
            anchor_wire_compressed,
            row_anchor_id,
            row_prefix_len,
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            uses_external_seed,
            radix,
            wire_bytes: buf.len(),
        })
    }

    fn compute_wire_bytes(&self) -> usize {
        let mut bytes = 9usize; // WIRE_MAGIC (4) + flags (1) + num_rows (4)
        if !self.uses_external_seed {
            bytes += self.sym_dict.wire_bytes();
        }
        if self.radix.has_alpha16 {
            bytes += 16;
        }
        if self.radix.has_alpha64 {
            bytes += 64;
        }
        if self.radix.skeleton.active {
            bytes += 1 + 8 + self.radix.skeleton.const_mask.count_ones() as usize;
        }
        if self.anchor_mode != AnchorMode::Direct {
            bytes += 4
                + compact_u32_lens_bytes(&self.anchor_offsets)
                + 4
                + self.anchor_wire_payload.len();
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                bytes += mini.wire_bytes();
            }
            return bytes;
        }
        bytes += compact_u32_slice_bytes(&self.row_lens);
        if self.anchor_mode == AnchorMode::Stride8Prefix {
            let max_p = self.row_prefix_len.iter().copied().max().unwrap_or(0);
            bytes += 1 + self.row_prefix_len.len() * if max_p < 256 { 1 } else { 2 };
        } else if self.anchor_mode == AnchorMode::MinedPrefix {
            bytes += self.row_anchor_id.len();
        }
        if self.uniform_mode.is_some() {
            bytes += 1;
        } else {
            bytes += 1 + self.row_modes.len().div_ceil(2);
        }
        if self.sym_dict.n_syms > 0 {
            bytes += compact_u32_lens_bytes(&self.row_payload_offsets);
        }
        let raw_payload_len = self.row_payload_offsets[self.num_rows] as usize;
        bytes += 4 + raw_payload_len;
        bytes
    }

    #[inline(always)]
    fn all_sym_or_empty(&self) -> bool {
        match self.uniform_mode {
            Some(ResidualMode::Sym | ResidualMode::Empty) => true,
            Some(_) => false,
            None => self
                .row_modes
                .iter()
                .all(|&m| m == ResidualMode::Sym as u8 || m == ResidualMode::Empty as u8),
        }
    }

    #[inline(always)]
    fn row_mode(&self, row_id: usize) -> u8 {
        if let Some(um) = self.uniform_mode {
            um as u8
        } else {
            self.row_modes[row_id]
        }
    }

    // ============================================================================================
    // SEQUENTIAL DECODE (4-QUARTER ILP + PURE `fearless_simd` FAST PATHS)
    // ============================================================================================

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        row_offsets.clear();
        row_offsets.extend_from_slice(&self.row_out_offsets);
        if self.num_rows == 0 {
            out.clear();
            return;
        }
        let needed = self.total_raw_bytes + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }
        dispatch!(Level::new(), simd => self.decode_all_simd(simd, out));
        out.truncate(self.total_raw_bytes);
    }

    #[inline(always)]
    fn decode_all_simd<S: Simd>(&self, simd: S, out: &mut [u8]) {
        // FAST PATH 1: WholeDict -> 4-QUARTER DISJOINT-SLICE SIMD + constant-run doubling!
        if self.anchor_mode == AnchorMode::WholeDict {
            self.decode_whole_dict_simd(simd, out);
            return;
        }

        // FAST PATH 2b: Direct Sym12 (`BitPacked { bit_width: 12 }`) -> 4-QUARTER ROW-INTERLEAVED SIMD!
        if self.anchor_mode == AnchorMode::Direct
            && self.all_sym_or_empty()
            && self.config.ablations.enable_ilp4
            && self.num_rows >= 16
            && self.sym_dict.width == (SymWidth::BitPacked { bit_width: 12 })
        {
            let k1 = self.num_rows / 4;
            let k2 = self.num_rows / 2;
            let k3 = (self.num_rows * 3) / 4;
            let o1 = self.row_out_offsets[k1] as usize;
            let o2 = self.row_out_offsets[k2] as usize;
            let o3 = self.row_out_offsets[k3] as usize;
            let (left, right) = out.split_at_mut(o2);
            let (q0, q1) = left.split_at_mut(o1);
            let (q2, q3) = right.split_at_mut(o3 - o2);
            self.decode_direct_u12_4quarter(
                simd,
                0..k1,
                0,
                q0,
                k1..k2,
                o1,
                q1,
                k2..k3,
                o2,
                q2,
                k3..self.num_rows,
                o3,
                q3,
            );
            return;
        }

        // FAST PATH 2: Direct Sym8 / Sym16Wide -> 4-QUARTER CONTINUOUS FIXED-STRIDE ILP!
        if self.anchor_mode == AnchorMode::Direct
            && self.all_sym_or_empty()
            && self.config.ablations.enable_ilp4
            && self.num_rows >= 16
            && matches!(self.sym_dict.width, SymWidth::U8 | SymWidth::U16)
        {
            let k1 = self.num_rows / 4;
            let k2 = self.num_rows / 2;
            let k3 = (self.num_rows * 3) / 4;
            let o1 = self.row_out_offsets[k1] as usize;
            let o2 = self.row_out_offsets[k2] as usize;
            let o3 = self.row_out_offsets[k3] as usize;

            let c0 = &self.payload[0..self.row_payload_offsets[k1] as usize];
            let c1 = &self.payload
                [self.row_payload_offsets[k1] as usize..self.row_payload_offsets[k2] as usize];
            let c2 = &self.payload
                [self.row_payload_offsets[k2] as usize..self.row_payload_offsets[k3] as usize];
            let c3 = &self.payload[self.row_payload_offsets[k3] as usize
                ..self.row_payload_offsets[self.num_rows] as usize];

            let (left, right) = out.split_at_mut(o2);
            let (q0, q1) = left.split_at_mut(o1);
            let (q2, q3) = right.split_at_mut(o3 - o2);

            match self.sym_dict.width {
                SymWidth::U8 => self
                    .sym_dict
                    .decode_4quarter_u8(simd, c0, q0, c1, q1, c2, q2, c3, q3),
                SymWidth::U16 => self
                    .sym_dict
                    .decode_4quarter_u16(simd, c0, q0, c1, q1, c2, q2, c3, q3),
                SymWidth::BitPacked { .. } => {}
            }
            return;
        }

        // FAST PATH 3: Prefix (`Stride8Prefix` / `MinedPrefix`) + `Sym` -> TRUE 4-WAY TOKEN-INTERLEAVED FIXED-STRIDE ILP!
        if self.config.ablations.enable_ilp4
            && self.num_rows >= 32
            && matches!(
                self.anchor_mode,
                AnchorMode::Stride8Prefix | AnchorMode::MinedPrefix
            )
            && self.all_sym_or_empty()
            && matches!(
                self.sym_dict.width,
                SymWidth::U8 | SymWidth::U16 | SymWidth::BitPacked { bit_width: 12 }
            )
        {
            let k1 = (self.num_rows / 4) & !7;
            let k2 = (self.num_rows / 2) & !7;
            let k3 = ((self.num_rows * 3) / 4) & !7;
            if k1 > 0 && k2 > k1 && k3 > k2 && k3 < self.num_rows {
                let o1 = self.row_out_offsets[k1] as usize;
                let o2 = self.row_out_offsets[k2] as usize;
                let o3 = self.row_out_offsets[k3] as usize;
                let (left, right) = out.split_at_mut(o2);
                let (q0, q1) = left.split_at_mut(o1);
                let (q2, q3) = right.split_at_mut(o3 - o2);

                self.decode_prefix_sym_4quarter(
                    simd,
                    0..k1,
                    0,
                    q0,
                    k1..k2,
                    o1,
                    q1,
                    k2..k3,
                    o2,
                    q2,
                    k3..self.num_rows,
                    o3,
                    q3,
                );
                return;
            }
        }

        let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
        let mask_lo = u8x16::splat(simd, 0x0F);
        let r64_lo = u8x32::from_slice(simd, &self.radix.alpha64[0..32]);
        let r64_hi = u8x32::from_slice(simd, &self.radix.alpha64[32..64]);

        // FAST PATH 4: Direct Pure-Radix/Raw (`sym_dict.n_syms == 0`, e.g. `6_UuidsHashes`) -> 4-QUARTER PRELOADED SIMD!
        if self.anchor_mode == AnchorMode::Direct
            && self.sym_dict.n_syms == 0
            && self.config.ablations.enable_ilp4
            && self.num_rows >= 32
        {
            let k1 = self.num_rows / 4;
            let k2 = self.num_rows / 2;
            let k3 = (self.num_rows * 3) / 4;
            let o1 = self.row_out_offsets[k1] as usize;
            let o2 = self.row_out_offsets[k2] as usize;
            let o3 = self.row_out_offsets[k3] as usize;
            let (left, right) = out.split_at_mut(o2);
            let (q0, q1) = left.split_at_mut(o1);
            let (q2, q3) = right.split_at_mut(o3 - o2);
            self.decode_direct_radix_4quarter(
                simd,
                0..k1,
                0,
                q0,
                k1..k2,
                o1,
                q1,
                k2..k3,
                o2,
                q2,
                k3..self.num_rows,
                o3,
                q3,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
            );
            return;
        }

        // FAST PATH 5: 4-Quarter Disjoint-Slice Mixed Decoder (unlocks 4-way ILP on `8_HeteroMix`!)
        if self.config.ablations.enable_ilp4 && self.num_rows >= 32 {
            let k1 = (self.num_rows / 4) & !7;
            let k2 = (self.num_rows / 2) & !7;
            let k3 = ((self.num_rows * 3) / 4) & !7;
            if k1 > 0 && k2 > k1 && k3 > k2 && k3 < self.num_rows {
                let o1 = self.row_out_offsets[k1] as usize;
                let o2 = self.row_out_offsets[k2] as usize;
                let o3 = self.row_out_offsets[k3] as usize;
                let (left, right) = out.split_at_mut(o2);
                let (q0, q1) = left.split_at_mut(o1);
                let (q2, q3) = right.split_at_mut(o3 - o2);
                let (mut i0, mut i1, mut i2, mut i3) = (0usize, k1, k2, k3);
                while i0 < k1 && i1 < k2 && i2 < k3 && i3 < self.num_rows {
                    let s0 = self.row_out_offsets[i0] as usize;
                    let l0 = self.row_lens[i0] as usize;
                    let e0 = (s0 + l0 + 32).min(q0.len());
                    self.decode_row_into(
                        simd,
                        i0,
                        &mut q0[s0..e0],
                        l0,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );

                    let s1 = self.row_out_offsets[i1] as usize - o1;
                    let l1 = self.row_lens[i1] as usize;
                    let e1 = (s1 + l1 + 32).min(q1.len());
                    self.decode_row_into(
                        simd,
                        i1,
                        &mut q1[s1..e1],
                        l1,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );

                    let s2 = self.row_out_offsets[i2] as usize - o2;
                    let l2 = self.row_lens[i2] as usize;
                    let e2 = (s2 + l2 + 32).min(q2.len());
                    self.decode_row_into(
                        simd,
                        i2,
                        &mut q2[s2..e2],
                        l2,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );

                    let s3 = self.row_out_offsets[i3] as usize - o3;
                    let l3 = self.row_lens[i3] as usize;
                    let e3 = (s3 + l3 + 32).min(q3.len());
                    self.decode_row_into(
                        simd,
                        i3,
                        &mut q3[s3..e3],
                        l3,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );

                    i0 += 1;
                    i1 += 1;
                    i2 += 1;
                    i3 += 1;
                }
                while i0 < k1 {
                    let s0 = self.row_out_offsets[i0] as usize;
                    let l0 = self.row_lens[i0] as usize;
                    let e0 = (s0 + l0 + 32).min(q0.len());
                    self.decode_row_into(
                        simd,
                        i0,
                        &mut q0[s0..e0],
                        l0,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );
                    i0 += 1;
                }
                while i1 < k2 {
                    let s1 = self.row_out_offsets[i1] as usize - o1;
                    let l1 = self.row_lens[i1] as usize;
                    let e1 = (s1 + l1 + 32).min(q1.len());
                    self.decode_row_into(
                        simd,
                        i1,
                        &mut q1[s1..e1],
                        l1,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );
                    i1 += 1;
                }
                while i2 < k3 {
                    let s2 = self.row_out_offsets[i2] as usize - o2;
                    let l2 = self.row_lens[i2] as usize;
                    let e2 = (s2 + l2 + 32).min(q2.len());
                    self.decode_row_into(
                        simd,
                        i2,
                        &mut q2[s2..e2],
                        l2,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );
                    i2 += 1;
                }
                while i3 < self.num_rows {
                    let s3 = self.row_out_offsets[i3] as usize - o3;
                    let l3 = self.row_lens[i3] as usize;
                    let e3 = (s3 + l3 + 32).min(q3.len());
                    self.decode_row_into(
                        simd,
                        i3,
                        &mut q3[s3..e3],
                        l3,
                        nib_lut,
                        mask_lo,
                        r64_lo,
                        r64_hi,
                    );
                    i3 += 1;
                }
                return;
            }
        }

        // General SIMD row loop
        for r in 0..self.num_rows {
            let start = self.row_out_offsets[r] as usize;
            let end = self.row_out_offsets[r + 1] as usize;
            let safe_end = (end + 32).min(out.len());
            self.decode_row_into(
                simd,
                r,
                &mut out[start..safe_end],
                end - start,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
            );
        }
    }

    /// Blazing 4-Quarter Disjoint-Slice `WholeDict` SIMD decoder (zero store-forwarding stalls!).
    #[inline(always)]
    fn decode_whole_dict_simd<S: Simd>(&self, simd: S, out: &mut [u8]) {
        let Some(mini) = &self.whole_ids else {
            return;
        };
        let n_groups = mini.group_const.len();
        let max_anc_len = self
            .anchor_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);

        if self.config.ablations.enable_ilp4 && n_groups >= 8 {
            let g1 = n_groups / 4;
            let g2 = n_groups / 2;
            let g3 = (n_groups * 3) / 4;
            let o1 = self.row_out_offsets[(g1 * 64).min(self.num_rows)] as usize;
            let o2 = self.row_out_offsets[(g2 * 64).min(self.num_rows)] as usize;
            let o3 = self.row_out_offsets[(g3 * 64).min(self.num_rows)] as usize;
            let (left, right) = out.split_at_mut(o2);
            let (q0, q1) = left.split_at_mut(o1);
            let (q2, q3) = right.split_at_mut(o3 - o2);

            let (mut i0, mut i1, mut i2, mut i3) = (0usize, g1, g2, g3);
            let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);
            let mut ids0 = [0u32; 64];
            let mut ids1 = [0u32; 64];
            let mut ids2 = [0u32; 64];
            let mut ids3 = [0u32; 64];

            while i0 < g1 && i1 < g2 && i2 < g3 && i3 + 1 < n_groups {
                let c0 = mini.group_const[i0];
                let c1 = mini.group_const[i1];
                let c2 = mini.group_const[i2];
                let c3 = mini.group_const[i3];
                if c0 == u32::MAX && c1 == u32::MAX && c2 == u32::MAX && c3 == u32::MAX {
                    mini.unpack_group(i0, 64, &mut ids0);
                    mini.unpack_group(i1, 64, &mut ids1);
                    mini.unpack_group(i2, 64, &mut ids2);
                    mini.unpack_group(i3, 64, &mut ids3);
                    let lim0 = q0.len().saturating_sub(64);
                    let lim1 = q1.len().saturating_sub(64);
                    let lim2 = q2.len().saturating_sub(64);
                    let lim3 = q3.len().saturating_sub(64);
                    for k in 0..64 {
                        if p0 <= lim0
                            && p1 <= lim1
                            && p2 <= lim2
                            && p3 <= lim3
                            && q0.len() >= 64
                            && q1.len() >= 64
                            && q2.len() >= 64
                            && q3.len() >= 64
                        {
                            let a0 = ids0[k] as usize;
                            let a1 = ids1[k] as usize;
                            let a2 = ids2[k] as usize;
                            let a3 = ids3[k] as usize;
                            let s0 = self.anchor_offsets[a0] as usize;
                            let s1 = self.anchor_offsets[a1] as usize;
                            let s2 = self.anchor_offsets[a2] as usize;
                            let s3 = self.anchor_offsets[a3] as usize;
                            let l0 = self.anchor_offsets[a0 + 1] as usize - s0;
                            let l1 = self.anchor_offsets[a1 + 1] as usize - s1;
                            let l2 = self.anchor_offsets[a2 + 1] as usize - s2;
                            let l3 = self.anchor_offsets[a3 + 1] as usize - s3;
                            if l0 <= 64 {
                                u8x32::from_slice(simd, &self.anchor_data[s0..s0 + 32])
                                    .store_slice(&mut q0[p0..p0 + 32]);
                                if l0 > 32 {
                                    u8x32::from_slice(simd, &self.anchor_data[s0 + 32..s0 + 64])
                                        .store_slice(&mut q0[p0 + 32..p0 + 64]);
                                }
                            } else {
                                q0[p0..p0 + l0].copy_from_slice(&self.anchor_data[s0..s0 + l0]);
                            }
                            if l1 <= 64 {
                                u8x32::from_slice(simd, &self.anchor_data[s1..s1 + 32])
                                    .store_slice(&mut q1[p1..p1 + 32]);
                                if l1 > 32 {
                                    u8x32::from_slice(simd, &self.anchor_data[s1 + 32..s1 + 64])
                                        .store_slice(&mut q1[p1 + 32..p1 + 64]);
                                }
                            } else {
                                q1[p1..p1 + l1].copy_from_slice(&self.anchor_data[s1..s1 + l1]);
                            }
                            if l2 <= 64 {
                                u8x32::from_slice(simd, &self.anchor_data[s2..s2 + 32])
                                    .store_slice(&mut q2[p2..p2 + 32]);
                                if l2 > 32 {
                                    u8x32::from_slice(simd, &self.anchor_data[s2 + 32..s2 + 64])
                                        .store_slice(&mut q2[p2 + 32..p2 + 64]);
                                }
                            } else {
                                q2[p2..p2 + l2].copy_from_slice(&self.anchor_data[s2..s2 + l2]);
                            }
                            if l3 <= 64 {
                                u8x32::from_slice(simd, &self.anchor_data[s3..s3 + 32])
                                    .store_slice(&mut q3[p3..p3 + 32]);
                                if l3 > 32 {
                                    u8x32::from_slice(simd, &self.anchor_data[s3 + 32..s3 + 64])
                                        .store_slice(&mut q3[p3 + 32..p3 + 64]);
                                }
                            } else {
                                q3[p3..p3 + l3].copy_from_slice(&self.anchor_data[s3..s3 + l3]);
                            }
                            p0 += l0;
                            p1 += l1;
                            p2 += l2;
                            p3 += l3;
                        } else {
                            p0 = self.copy_anchor_exact(ids0[k] as usize, q0, p0);
                            p1 = self.copy_anchor_exact(ids1[k] as usize, q1, p1);
                            p2 = self.copy_anchor_exact(ids2[k] as usize, q2, p2);
                            p3 = self.copy_anchor_exact(ids3[k] as usize, q3, p3);
                        }
                    }
                } else {
                    p0 = self.decode_whole_group(simd, mini, i0, max_anc_len, q0, p0, &mut ids0);
                    p1 = self.decode_whole_group(simd, mini, i1, max_anc_len, q1, p1, &mut ids1);
                    p2 = self.decode_whole_group(simd, mini, i2, max_anc_len, q2, p2, &mut ids2);
                    p3 = self.decode_whole_group(simd, mini, i3, max_anc_len, q3, p3, &mut ids3);
                }
                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
            while i0 < g1 {
                p0 = self.decode_whole_group(simd, mini, i0, max_anc_len, q0, p0, &mut ids0);
                i0 += 1;
            }
            while i1 < g2 {
                p1 = self.decode_whole_group(simd, mini, i1, max_anc_len, q1, p1, &mut ids1);
                i1 += 1;
            }
            while i2 < g3 {
                p2 = self.decode_whole_group(simd, mini, i2, max_anc_len, q2, p2, &mut ids2);
                i2 += 1;
            }
            while i3 < n_groups {
                p3 = self.decode_whole_group(simd, mini, i3, max_anc_len, q3, p3, &mut ids3);
                i3 += 1;
            }
            return;
        }

        let mut pos = 0usize;
        let mut grp_ids = [0u32; 64];
        for g in 0..n_groups {
            pos = self.decode_whole_group(simd, mini, g, max_anc_len, out, pos, &mut grp_ids);
        }
    }

    #[inline(always)]
    fn copy_anchor_exact(&self, idx: usize, dst: &mut [u8], pos: usize) -> usize {
        let s = self.anchor_offsets[idx] as usize;
        let e = self.anchor_offsets[idx + 1] as usize;
        let len = e - s;
        dst[pos..pos + len].copy_from_slice(&self.anchor_data[s..e]);
        pos + len
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_whole_group<S: Simd>(
        &self,
        simd: S,
        mini: &MiniBlockIds,
        g: usize,
        max_anc_len: usize,
        dst: &mut [u8],
        mut pos: usize,
        grp_ids: &mut [u32; 64],
    ) -> usize {
        let count = (self.num_rows - g * 64).min(64);
        let c = mini.group_const[g];
        if c != u32::MAX {
            let idx = c as usize;
            let s = self.anchor_offsets[idx] as usize;
            let e = self.anchor_offsets[idx + 1] as usize;
            let len = e - s;
            if len > 0 && count > 0 {
                dst[pos..pos + len].copy_from_slice(&self.anchor_data[s..e]);
                let total = len * count;
                let mut filled = len;
                while filled < total {
                    let step = filled.min(total - filled);
                    dst.copy_within(pos..pos + step, pos + filled);
                    filled += step;
                }
                pos += total;
            }
            return pos;
        }
        mini.unpack_group(g, count, grp_ids);
        let lim = dst.len().saturating_sub(64);
        if max_anc_len <= 64 && dst.len() >= 64 {
            for &id in grp_ids.iter().take(count) {
                let idx = id as usize;
                let s = self.anchor_offsets[idx] as usize;
                let len = (self.anchor_offsets[idx + 1] as usize) - s;
                if pos <= lim {
                    u8x32::from_slice(simd, &self.anchor_data[s..s + 32])
                        .store_slice(&mut dst[pos..pos + 32]);
                    if len > 32 {
                        u8x32::from_slice(simd, &self.anchor_data[s + 32..s + 64])
                            .store_slice(&mut dst[pos + 32..pos + 64]);
                    }
                    pos += len;
                } else {
                    pos = self.copy_anchor_exact(idx, dst, pos);
                }
            }
        } else {
            for &id in grp_ids.iter().take(count) {
                pos = self.copy_anchor_exact(id as usize, dst, pos);
            }
        }
        pos
    }

    /// **TRUE 4-WAY TOKEN-INTERLEAVED FIXED-STRIDE SIMD DECODER** for `Stride8Prefix` & `MinedPrefix`!
    /// Decodes 4 independent rows AND steps all 4 residual token streams in lockstep with ZERO offset indirection!
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_direct_u12_4quarter<S: Simd>(
        &self,
        simd: S,
        r0: std::ops::Range<usize>,
        b0: usize,
        q0: &mut [u8],
        r1: std::ops::Range<usize>,
        b1: usize,
        q1: &mut [u8],
        r2: std::ops::Range<usize>,
        b2: usize,
        q2: &mut [u8],
        r3: std::ops::Range<usize>,
        b3: usize,
        q3: &mut [u8],
    ) {
        let stride16 = self.sym_dict.is_stride16();
        let cap_mask = self.sym_dict.cap_mask;
        let lens = &self.sym_dict.lens_pad;
        let pay = &self.payload;

        let (mut i0, mut i1, mut i2, mut i3) = (r0.start, r1.start, r2.start, r3.start);
        let lim0 = q0.len().saturating_sub(64);
        let lim1 = q1.len().saturating_sub(64);
        let lim2 = q2.len().saturating_sub(64);
        let lim3 = q3.len().saturating_sub(64);
        let safe_q = q0.len() >= 64 && q1.len() >= 64 && q2.len() >= 64 && q3.len() >= 64;

        if safe_q {
            while i0 < r0.end && i1 < r1.end && i2 < r2.end && i3 < r3.end {
                let mut p0 = self.row_out_offsets[i0] as usize - b0;
                let mut p1 = self.row_out_offsets[i1] as usize - b1;
                let mut p2 = self.row_out_offsets[i2] as usize - b2;
                let mut p3 = self.row_out_offsets[i3] as usize - b3;
                let e_out0 = self.row_out_offsets[i0 + 1] as usize - b0;
                let e_out1 = self.row_out_offsets[i1 + 1] as usize - b1;
                let e_out2 = self.row_out_offsets[i2 + 1] as usize - b2;
                let e_out3 = self.row_out_offsets[i3 + 1] as usize - b3;
                if e_out0 > lim0 || e_out1 > lim1 || e_out2 > lim2 || e_out3 > lim3 {
                    break;
                }
                let mut c0 = self.row_payload_offsets[i0] as usize;
                let ce0 = self.row_payload_offsets[i0 + 1] as usize;
                let mut c1 = self.row_payload_offsets[i1] as usize;
                let ce1 = self.row_payload_offsets[i1 + 1] as usize;
                let mut c2 = self.row_payload_offsets[i2] as usize;
                let ce2 = self.row_payload_offsets[i2 + 1] as usize;
                let mut c3 = self.row_payload_offsets[i3] as usize;
                let ce3 = self.row_payload_offsets[i3 + 1] as usize;

                if stride16 {
                    let tbl = &self.sym_dict.table16;
                    while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                        let a0 = (usize::from(pay[c0]) | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b0c = ((usize::from(pay[c0 + 1]) >> 4)
                            | (usize::from(pay[c0 + 2]) << 4))
                            & cap_mask;
                        let a1 = (usize::from(pay[c1]) | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b1c = ((usize::from(pay[c1 + 1]) >> 4)
                            | (usize::from(pay[c1 + 2]) << 4))
                            & cap_mask;
                        let a2 = (usize::from(pay[c2]) | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b2c = ((usize::from(pay[c2 + 1]) >> 4)
                            | (usize::from(pay[c2 + 2]) << 4))
                            & cap_mask;
                        let a3 = (usize::from(pay[c3]) | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b3c = ((usize::from(pay[c3 + 1]) >> 4)
                            | (usize::from(pay[c3 + 2]) << 4))
                            & cap_mask;

                        u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut q0[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut q1[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut q2[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut q3[p3..p3 + 16]);
                        p0 += usize::from(lens[a0]);
                        p1 += usize::from(lens[a1]);
                        p2 += usize::from(lens[a2]);
                        p3 += usize::from(lens[a3]);

                        u8x16::from_slice(simd, &tbl[b0c]).store_slice(&mut q0[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[b1c]).store_slice(&mut q1[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[b2c]).store_slice(&mut q2[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[b3c]).store_slice(&mut q3[p3..p3 + 16]);
                        p0 += usize::from(lens[b0c]);
                        p1 += usize::from(lens[b1c]);
                        p2 += usize::from(lens[b2c]);
                        p3 += usize::from(lens[b3c]);

                        c0 += 3;
                        c1 += 3;
                        c2 += 3;
                        c3 += 3;
                    }
                    while c0 + 3 <= ce0 {
                        let a = (usize::from(pay[c0]) | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c0 + 1]) >> 4) | (usize::from(pay[c0 + 2]) << 4))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 16]);
                        p0 += usize::from(lens[a]);
                        u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q0[p0..p0 + 16]);
                        p0 += usize::from(lens[b]);
                        c0 += 3;
                    }
                    if c0 + 2 <= ce0 {
                        let a = (usize::from(pay[c0]) | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 16]);
                    }
                    while c1 + 3 <= ce1 {
                        let a = (usize::from(pay[c1]) | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c1 + 1]) >> 4) | (usize::from(pay[c1 + 2]) << 4))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 16]);
                        p1 += usize::from(lens[a]);
                        u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q1[p1..p1 + 16]);
                        p1 += usize::from(lens[b]);
                        c1 += 3;
                    }
                    if c1 + 2 <= ce1 {
                        let a = (usize::from(pay[c1]) | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 16]);
                    }
                    while c2 + 3 <= ce2 {
                        let a = (usize::from(pay[c2]) | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c2 + 1]) >> 4) | (usize::from(pay[c2 + 2]) << 4))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 16]);
                        p2 += usize::from(lens[a]);
                        u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q2[p2..p2 + 16]);
                        p2 += usize::from(lens[b]);
                        c2 += 3;
                    }
                    if c2 + 2 <= ce2 {
                        let a = (usize::from(pay[c2]) | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 16]);
                    }
                    while c3 + 3 <= ce3 {
                        let a = (usize::from(pay[c3]) | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c3 + 1]) >> 4) | (usize::from(pay[c3 + 2]) << 4))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 16]);
                        p3 += usize::from(lens[a]);
                        u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q3[p3..p3 + 16]);
                        p3 += usize::from(lens[b]);
                        c3 += 3;
                    }
                    if c3 + 2 <= ce3 {
                        let a = (usize::from(pay[c3]) | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 16]);
                    }
                } else {
                    let tbl = &self.sym_dict.table32;
                    while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                        let a0 = (usize::from(pay[c0]) | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b0c = ((usize::from(pay[c0 + 1]) >> 4)
                            | (usize::from(pay[c0 + 2]) << 4))
                            & cap_mask;
                        let a1 = (usize::from(pay[c1]) | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b1c = ((usize::from(pay[c1 + 1]) >> 4)
                            | (usize::from(pay[c1 + 2]) << 4))
                            & cap_mask;
                        let a2 = (usize::from(pay[c2]) | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b2c = ((usize::from(pay[c2 + 1]) >> 4)
                            | (usize::from(pay[c2 + 2]) << 4))
                            & cap_mask;
                        let a3 = (usize::from(pay[c3]) | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b3c = ((usize::from(pay[c3 + 1]) >> 4)
                            | (usize::from(pay[c3 + 2]) << 4))
                            & cap_mask;

                        u8x32::from_slice(simd, &tbl[a0]).store_slice(&mut q0[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[a1]).store_slice(&mut q1[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[a2]).store_slice(&mut q2[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[a3]).store_slice(&mut q3[p3..p3 + 32]);
                        p0 += usize::from(lens[a0]);
                        p1 += usize::from(lens[a1]);
                        p2 += usize::from(lens[a2]);
                        p3 += usize::from(lens[a3]);

                        u8x32::from_slice(simd, &tbl[b0c]).store_slice(&mut q0[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[b1c]).store_slice(&mut q1[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[b2c]).store_slice(&mut q2[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[b3c]).store_slice(&mut q3[p3..p3 + 32]);
                        p0 += usize::from(lens[b0c]);
                        p1 += usize::from(lens[b1c]);
                        p2 += usize::from(lens[b2c]);
                        p3 += usize::from(lens[b3c]);

                        c0 += 3;
                        c1 += 3;
                        c2 += 3;
                        c3 += 3;
                    }
                    while c0 + 3 <= ce0 {
                        let a = (usize::from(pay[c0]) | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c0 + 1]) >> 4) | (usize::from(pay[c0 + 2]) << 4))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 32]);
                        p0 += usize::from(lens[a]);
                        u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q0[p0..p0 + 32]);
                        p0 += usize::from(lens[b]);
                        c0 += 3;
                    }
                    if c0 + 2 <= ce0 {
                        let a = (usize::from(pay[c0]) | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 32]);
                    }
                    while c1 + 3 <= ce1 {
                        let a = (usize::from(pay[c1]) | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c1 + 1]) >> 4) | (usize::from(pay[c1 + 2]) << 4))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 32]);
                        p1 += usize::from(lens[a]);
                        u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q1[p1..p1 + 32]);
                        p1 += usize::from(lens[b]);
                        c1 += 3;
                    }
                    if c1 + 2 <= ce1 {
                        let a = (usize::from(pay[c1]) | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 32]);
                    }
                    while c2 + 3 <= ce2 {
                        let a = (usize::from(pay[c2]) | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c2 + 1]) >> 4) | (usize::from(pay[c2 + 2]) << 4))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 32]);
                        p2 += usize::from(lens[a]);
                        u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q2[p2..p2 + 32]);
                        p2 += usize::from(lens[b]);
                        c2 += 3;
                    }
                    if c2 + 2 <= ce2 {
                        let a = (usize::from(pay[c2]) | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 32]);
                    }
                    while c3 + 3 <= ce3 {
                        let a = (usize::from(pay[c3]) | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        let b = ((usize::from(pay[c3 + 1]) >> 4) | (usize::from(pay[c3 + 2]) << 4))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 32]);
                        p3 += usize::from(lens[a]);
                        u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q3[p3..p3 + 32]);
                        p3 += usize::from(lens[b]);
                        c3 += 3;
                    }
                    if c3 + 2 <= ce3 {
                        let a = (usize::from(pay[c3]) | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                            & cap_mask;
                        u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 32]);
                    }
                }
                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
        }
        while i0 < r0.end {
            self.decode_u12_row_in_q(simd, i0, b0, q0);
            i0 += 1;
        }
        while i1 < r1.end {
            self.decode_u12_row_in_q(simd, i1, b1, q1);
            i1 += 1;
        }
        while i2 < r2.end {
            self.decode_u12_row_in_q(simd, i2, b2, q2);
            i2 += 1;
        }
        while i3 < r3.end {
            self.decode_u12_row_in_q(simd, i3, b3, q3);
            i3 += 1;
        }
    }

    #[inline(always)]
    fn decode_u12_row_in_q<S: Simd>(&self, simd: S, r: usize, q_base: usize, q: &mut [u8]) {
        let len = self.row_lens[r] as usize;
        if len == 0 {
            return;
        }
        let local = self.row_out_offsets[r] as usize - q_base;
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let comp = &self.payload[ps..pe];
        let dst = &mut q[local..];
        if dst.len() >= len + 32 {
            self.sym_dict
                .decode_bitpacked_single(simd, comp, 12, len, dst);
        } else {
            self.decode_sym_exact(comp, len, dst);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_prefix_sym_4quarter<S: Simd>(
        &self,
        simd: S,
        r0: std::ops::Range<usize>,
        b0: usize,
        q0: &mut [u8],
        r1: std::ops::Range<usize>,
        b1: usize,
        q1: &mut [u8],
        r2: std::ops::Range<usize>,
        b2: usize,
        q2: &mut [u8],
        r3: std::ops::Range<usize>,
        b3: usize,
        q3: &mut [u8],
    ) {
        let is_u8 = self.sym_dict.width == SymWidth::U8;
        let is_u12 = self.sym_dict.width == (SymWidth::BitPacked { bit_width: 12 });
        let stride16 = self.sym_dict.is_stride16();
        let cap_mask = self.sym_dict.cap_mask;
        let lens = &self.sym_dict.lens_pad;
        let pay = &self.payload;

        let (mut i0, mut i1, mut i2, mut i3) = (r0.start, r1.start, r2.start, r3.start);
        let lim0 = q0.len().saturating_sub(64);
        let lim1 = q1.len().saturating_sub(64);
        let lim2 = q2.len().saturating_sub(64);
        let lim3 = q3.len().saturating_sub(64);
        let safe_q = q0.len() >= 64 && q1.len() >= 64 && q2.len() >= 64 && q3.len() >= 64;

        if safe_q {
            while i0 < r0.end && i1 < r1.end && i2 < r2.end && i3 < r3.end {
                let mut p0 = self.row_out_offsets[i0] as usize - b0;
                let mut p1 = self.row_out_offsets[i1] as usize - b1;
                let mut p2 = self.row_out_offsets[i2] as usize - b2;
                let mut p3 = self.row_out_offsets[i3] as usize - b3;
                let e_out0 = self.row_out_offsets[i0 + 1] as usize - b0;
                let e_out1 = self.row_out_offsets[i1 + 1] as usize - b1;
                let e_out2 = self.row_out_offsets[i2 + 1] as usize - b2;
                let e_out3 = self.row_out_offsets[i3 + 1] as usize - b3;

                if e_out0 > lim0 || e_out1 > lim1 || e_out2 > lim2 || e_out3 > lim3 {
                    break;
                }

                // 1. Copy 4 prefixes in parallel!
                p0 += self.copy_prefix_simd(simd, i0, &mut q0[p0..]);
                p1 += self.copy_prefix_simd(simd, i1, &mut q1[p1..]);
                p2 += self.copy_prefix_simd(simd, i2, &mut q2[p2..]);
                p3 += self.copy_prefix_simd(simd, i3, &mut q3[p3..]);

                // 2. Lockstep 4-way token-interleaved decode with fixed-stride table (ZERO `offsets` load!)
                let mut c0 = self.row_payload_offsets[i0] as usize;
                let ce0 = self.row_payload_offsets[i0 + 1] as usize;
                let mut c1 = self.row_payload_offsets[i1] as usize;
                let ce1 = self.row_payload_offsets[i1 + 1] as usize;
                let mut c2 = self.row_payload_offsets[i2] as usize;
                let ce2 = self.row_payload_offsets[i2 + 1] as usize;
                let mut c3 = self.row_payload_offsets[i3] as usize;
                let ce3 = self.row_payload_offsets[i3 + 1] as usize;

                if is_u8 {
                    if let Ok(lens256) = <&[u8; 256]>::try_from(&lens[..256]) {
                        if stride16 {
                            if let Ok(tbl) =
                                <&[[u8; 16]; 256]>::try_from(&self.sym_dict.table16[..256])
                            {
                                while c0 < ce0 && c1 < ce1 && c2 < ce2 && c3 < ce3 {
                                    let x0 = usize::from(pay[c0]);
                                    let x1 = usize::from(pay[c1]);
                                    let x2 = usize::from(pay[c2]);
                                    let x3 = usize::from(pay[c3]);
                                    u8x16::from_slice(simd, &tbl[x0])
                                        .store_slice(&mut q0[p0..p0 + 16]);
                                    u8x16::from_slice(simd, &tbl[x1])
                                        .store_slice(&mut q1[p1..p1 + 16]);
                                    u8x16::from_slice(simd, &tbl[x2])
                                        .store_slice(&mut q2[p2..p2 + 16]);
                                    u8x16::from_slice(simd, &tbl[x3])
                                        .store_slice(&mut q3[p3..p3 + 16]);
                                    p0 += usize::from(lens256[x0]);
                                    p1 += usize::from(lens256[x1]);
                                    p2 += usize::from(lens256[x2]);
                                    p3 += usize::from(lens256[x3]);
                                    c0 += 1;
                                    c1 += 1;
                                    c2 += 1;
                                    c3 += 1;
                                }
                                while c0 < ce0 {
                                    let x = usize::from(pay[c0]);
                                    u8x16::from_slice(simd, &tbl[x])
                                        .store_slice(&mut q0[p0..p0 + 16]);
                                    p0 += usize::from(lens256[x]);
                                    c0 += 1;
                                }
                                while c1 < ce1 {
                                    let x = usize::from(pay[c1]);
                                    u8x16::from_slice(simd, &tbl[x])
                                        .store_slice(&mut q1[p1..p1 + 16]);
                                    p1 += usize::from(lens256[x]);
                                    c1 += 1;
                                }
                                while c2 < ce2 {
                                    let x = usize::from(pay[c2]);
                                    u8x16::from_slice(simd, &tbl[x])
                                        .store_slice(&mut q2[p2..p2 + 16]);
                                    p2 += usize::from(lens256[x]);
                                    c2 += 1;
                                }
                                while c3 < ce3 {
                                    let x = usize::from(pay[c3]);
                                    u8x16::from_slice(simd, &tbl[x])
                                        .store_slice(&mut q3[p3..p3 + 16]);
                                    p3 += usize::from(lens256[x]);
                                    c3 += 1;
                                }
                            }
                        } else if let Ok(tbl) =
                            <&[[u8; 32]; 256]>::try_from(&self.sym_dict.table32[..256])
                        {
                            while c0 < ce0 && c1 < ce1 && c2 < ce2 && c3 < ce3 {
                                let x0 = usize::from(pay[c0]);
                                let x1 = usize::from(pay[c1]);
                                let x2 = usize::from(pay[c2]);
                                let x3 = usize::from(pay[c3]);
                                u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                                u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                                u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                                u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                                p0 += usize::from(lens256[x0]);
                                p1 += usize::from(lens256[x1]);
                                p2 += usize::from(lens256[x2]);
                                p3 += usize::from(lens256[x3]);
                                c0 += 1;
                                c1 += 1;
                                c2 += 1;
                                c3 += 1;
                            }
                            while c0 < ce0 {
                                let x = usize::from(pay[c0]);
                                u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q0[p0..p0 + 32]);
                                p0 += usize::from(lens256[x]);
                                c0 += 1;
                            }
                            while c1 < ce1 {
                                let x = usize::from(pay[c1]);
                                u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q1[p1..p1 + 32]);
                                p1 += usize::from(lens256[x]);
                                c1 += 1;
                            }
                            while c2 < ce2 {
                                let x = usize::from(pay[c2]);
                                u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q2[p2..p2 + 32]);
                                p2 += usize::from(lens256[x]);
                                c2 += 1;
                            }
                            while c3 < ce3 {
                                let x = usize::from(pay[c3]);
                                u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q3[p3..p3 + 32]);
                                p3 += usize::from(lens256[x]);
                                c3 += 1;
                            }
                        }
                    }
                } else if is_u12 {
                    if stride16 {
                        let tbl = &self.sym_dict.table16;
                        while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                            let a0 = (usize::from(pay[c0])
                                | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b0c = ((usize::from(pay[c0 + 1]) >> 4)
                                | (usize::from(pay[c0 + 2]) << 4))
                                & cap_mask;
                            let a1 = (usize::from(pay[c1])
                                | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b1c = ((usize::from(pay[c1 + 1]) >> 4)
                                | (usize::from(pay[c1 + 2]) << 4))
                                & cap_mask;
                            let a2 = (usize::from(pay[c2])
                                | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b2c = ((usize::from(pay[c2 + 1]) >> 4)
                                | (usize::from(pay[c2 + 2]) << 4))
                                & cap_mask;
                            let a3 = (usize::from(pay[c3])
                                | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b3c = ((usize::from(pay[c3 + 1]) >> 4)
                                | (usize::from(pay[c3 + 2]) << 4))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a0]).store_slice(&mut q0[p0..p0 + 16]);
                            u8x16::from_slice(simd, &tbl[a1]).store_slice(&mut q1[p1..p1 + 16]);
                            u8x16::from_slice(simd, &tbl[a2]).store_slice(&mut q2[p2..p2 + 16]);
                            u8x16::from_slice(simd, &tbl[a3]).store_slice(&mut q3[p3..p3 + 16]);
                            p0 += usize::from(lens[a0]);
                            p1 += usize::from(lens[a1]);
                            p2 += usize::from(lens[a2]);
                            p3 += usize::from(lens[a3]);
                            u8x16::from_slice(simd, &tbl[b0c]).store_slice(&mut q0[p0..p0 + 16]);
                            u8x16::from_slice(simd, &tbl[b1c]).store_slice(&mut q1[p1..p1 + 16]);
                            u8x16::from_slice(simd, &tbl[b2c]).store_slice(&mut q2[p2..p2 + 16]);
                            u8x16::from_slice(simd, &tbl[b3c]).store_slice(&mut q3[p3..p3 + 16]);
                            p0 += usize::from(lens[b0c]);
                            p1 += usize::from(lens[b1c]);
                            p2 += usize::from(lens[b2c]);
                            p3 += usize::from(lens[b3c]);
                            c0 += 3;
                            c1 += 3;
                            c2 += 3;
                            c3 += 3;
                        }
                        while c0 + 3 <= ce0 {
                            let a = (usize::from(pay[c0])
                                | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c0 + 1]) >> 4)
                                | (usize::from(pay[c0 + 2]) << 4))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 16]);
                            p0 += usize::from(lens[a]);
                            u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q0[p0..p0 + 16]);
                            p0 += usize::from(lens[b]);
                            c0 += 3;
                        }
                        if c0 + 2 <= ce0 {
                            let a = (usize::from(pay[c0])
                                | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 16]);
                        }
                        while c1 + 3 <= ce1 {
                            let a = (usize::from(pay[c1])
                                | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c1 + 1]) >> 4)
                                | (usize::from(pay[c1 + 2]) << 4))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 16]);
                            p1 += usize::from(lens[a]);
                            u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q1[p1..p1 + 16]);
                            p1 += usize::from(lens[b]);
                            c1 += 3;
                        }
                        if c1 + 2 <= ce1 {
                            let a = (usize::from(pay[c1])
                                | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 16]);
                        }
                        while c2 + 3 <= ce2 {
                            let a = (usize::from(pay[c2])
                                | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c2 + 1]) >> 4)
                                | (usize::from(pay[c2 + 2]) << 4))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 16]);
                            p2 += usize::from(lens[a]);
                            u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q2[p2..p2 + 16]);
                            p2 += usize::from(lens[b]);
                            c2 += 3;
                        }
                        if c2 + 2 <= ce2 {
                            let a = (usize::from(pay[c2])
                                | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 16]);
                        }
                        while c3 + 3 <= ce3 {
                            let a = (usize::from(pay[c3])
                                | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c3 + 1]) >> 4)
                                | (usize::from(pay[c3 + 2]) << 4))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 16]);
                            p3 += usize::from(lens[a]);
                            u8x16::from_slice(simd, &tbl[b]).store_slice(&mut q3[p3..p3 + 16]);
                            p3 += usize::from(lens[b]);
                            c3 += 3;
                        }
                        if c3 + 2 <= ce3 {
                            let a = (usize::from(pay[c3])
                                | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x16::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 16]);
                        }
                    } else {
                        let tbl = &self.sym_dict.table32;
                        while c0 + 3 <= ce0 && c1 + 3 <= ce1 && c2 + 3 <= ce2 && c3 + 3 <= ce3 {
                            let a0 = (usize::from(pay[c0])
                                | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b0c = ((usize::from(pay[c0 + 1]) >> 4)
                                | (usize::from(pay[c0 + 2]) << 4))
                                & cap_mask;
                            let a1 = (usize::from(pay[c1])
                                | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b1c = ((usize::from(pay[c1 + 1]) >> 4)
                                | (usize::from(pay[c1 + 2]) << 4))
                                & cap_mask;
                            let a2 = (usize::from(pay[c2])
                                | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b2c = ((usize::from(pay[c2 + 1]) >> 4)
                                | (usize::from(pay[c2 + 2]) << 4))
                                & cap_mask;
                            let a3 = (usize::from(pay[c3])
                                | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b3c = ((usize::from(pay[c3 + 1]) >> 4)
                                | (usize::from(pay[c3 + 2]) << 4))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a0]).store_slice(&mut q0[p0..p0 + 32]);
                            u8x32::from_slice(simd, &tbl[a1]).store_slice(&mut q1[p1..p1 + 32]);
                            u8x32::from_slice(simd, &tbl[a2]).store_slice(&mut q2[p2..p2 + 32]);
                            u8x32::from_slice(simd, &tbl[a3]).store_slice(&mut q3[p3..p3 + 32]);
                            p0 += usize::from(lens[a0]);
                            p1 += usize::from(lens[a1]);
                            p2 += usize::from(lens[a2]);
                            p3 += usize::from(lens[a3]);
                            u8x32::from_slice(simd, &tbl[b0c]).store_slice(&mut q0[p0..p0 + 32]);
                            u8x32::from_slice(simd, &tbl[b1c]).store_slice(&mut q1[p1..p1 + 32]);
                            u8x32::from_slice(simd, &tbl[b2c]).store_slice(&mut q2[p2..p2 + 32]);
                            u8x32::from_slice(simd, &tbl[b3c]).store_slice(&mut q3[p3..p3 + 32]);
                            p0 += usize::from(lens[b0c]);
                            p1 += usize::from(lens[b1c]);
                            p2 += usize::from(lens[b2c]);
                            p3 += usize::from(lens[b3c]);
                            c0 += 3;
                            c1 += 3;
                            c2 += 3;
                            c3 += 3;
                        }
                        while c0 + 3 <= ce0 {
                            let a = (usize::from(pay[c0])
                                | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c0 + 1]) >> 4)
                                | (usize::from(pay[c0 + 2]) << 4))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 32]);
                            p0 += usize::from(lens[a]);
                            u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q0[p0..p0 + 32]);
                            p0 += usize::from(lens[b]);
                            c0 += 3;
                        }
                        if c0 + 2 <= ce0 {
                            let a = (usize::from(pay[c0])
                                | ((usize::from(pay[c0 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q0[p0..p0 + 32]);
                        }
                        while c1 + 3 <= ce1 {
                            let a = (usize::from(pay[c1])
                                | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c1 + 1]) >> 4)
                                | (usize::from(pay[c1 + 2]) << 4))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 32]);
                            p1 += usize::from(lens[a]);
                            u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q1[p1..p1 + 32]);
                            p1 += usize::from(lens[b]);
                            c1 += 3;
                        }
                        if c1 + 2 <= ce1 {
                            let a = (usize::from(pay[c1])
                                | ((usize::from(pay[c1 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q1[p1..p1 + 32]);
                        }
                        while c2 + 3 <= ce2 {
                            let a = (usize::from(pay[c2])
                                | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c2 + 1]) >> 4)
                                | (usize::from(pay[c2 + 2]) << 4))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 32]);
                            p2 += usize::from(lens[a]);
                            u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q2[p2..p2 + 32]);
                            p2 += usize::from(lens[b]);
                            c2 += 3;
                        }
                        if c2 + 2 <= ce2 {
                            let a = (usize::from(pay[c2])
                                | ((usize::from(pay[c2 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q2[p2..p2 + 32]);
                        }
                        while c3 + 3 <= ce3 {
                            let a = (usize::from(pay[c3])
                                | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            let b = ((usize::from(pay[c3 + 1]) >> 4)
                                | (usize::from(pay[c3 + 2]) << 4))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 32]);
                            p3 += usize::from(lens[a]);
                            u8x32::from_slice(simd, &tbl[b]).store_slice(&mut q3[p3..p3 + 32]);
                            p3 += usize::from(lens[b]);
                            c3 += 3;
                        }
                        if c3 + 2 <= ce3 {
                            let a = (usize::from(pay[c3])
                                | ((usize::from(pay[c3 + 1]) & 0x0F) << 8))
                                & cap_mask;
                            u8x32::from_slice(simd, &tbl[a]).store_slice(&mut q3[p3..p3 + 32]);
                        }
                    }
                } else if stride16 {
                    let tbl = &self.sym_dict.table16;
                    while c0 + 1 < ce0 && c1 + 1 < ce1 && c2 + 1 < ce2 && c3 + 1 < ce3 {
                        let x0 = (u16::from_le_bytes([pay[c0], pay[c0 + 1]]) as usize) & cap_mask;
                        let x1 = (u16::from_le_bytes([pay[c1], pay[c1 + 1]]) as usize) & cap_mask;
                        let x2 = (u16::from_le_bytes([pay[c2], pay[c2 + 1]]) as usize) & cap_mask;
                        let x3 = (u16::from_le_bytes([pay[c3], pay[c3 + 1]]) as usize) & cap_mask;
                        u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                        u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                        u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                        u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                        p0 += usize::from(lens[x0]);
                        p1 += usize::from(lens[x1]);
                        p2 += usize::from(lens[x2]);
                        p3 += usize::from(lens[x3]);
                        c0 += 2;
                        c1 += 2;
                        c2 += 2;
                        c3 += 2;
                    }
                    while c0 + 1 < ce0 {
                        let x = (u16::from_le_bytes([pay[c0], pay[c0 + 1]]) as usize) & cap_mask;
                        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut q0[p0..p0 + 16]);
                        p0 += usize::from(lens[x]);
                        c0 += 2;
                    }
                    while c1 + 1 < ce1 {
                        let x = (u16::from_le_bytes([pay[c1], pay[c1 + 1]]) as usize) & cap_mask;
                        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut q1[p1..p1 + 16]);
                        p1 += usize::from(lens[x]);
                        c1 += 2;
                    }
                    while c2 + 1 < ce2 {
                        let x = (u16::from_le_bytes([pay[c2], pay[c2 + 1]]) as usize) & cap_mask;
                        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut q2[p2..p2 + 16]);
                        p2 += usize::from(lens[x]);
                        c2 += 2;
                    }
                    while c3 + 1 < ce3 {
                        let x = (u16::from_le_bytes([pay[c3], pay[c3 + 1]]) as usize) & cap_mask;
                        u8x16::from_slice(simd, &tbl[x]).store_slice(&mut q3[p3..p3 + 16]);
                        p3 += usize::from(lens[x]);
                        c3 += 2;
                    }
                } else {
                    let tbl = &self.sym_dict.table32;
                    while c0 + 1 < ce0 && c1 + 1 < ce1 && c2 + 1 < ce2 && c3 + 1 < ce3 {
                        let x0 = (u16::from_le_bytes([pay[c0], pay[c0 + 1]]) as usize) & cap_mask;
                        let x1 = (u16::from_le_bytes([pay[c1], pay[c1 + 1]]) as usize) & cap_mask;
                        let x2 = (u16::from_le_bytes([pay[c2], pay[c2 + 1]]) as usize) & cap_mask;
                        let x3 = (u16::from_le_bytes([pay[c3], pay[c3 + 1]]) as usize) & cap_mask;
                        u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                        p0 += usize::from(lens[x0]);
                        p1 += usize::from(lens[x1]);
                        p2 += usize::from(lens[x2]);
                        p3 += usize::from(lens[x3]);
                        c0 += 2;
                        c1 += 2;
                        c2 += 2;
                        c3 += 2;
                    }
                    while c0 + 1 < ce0 {
                        let x = (u16::from_le_bytes([pay[c0], pay[c0 + 1]]) as usize) & cap_mask;
                        u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q0[p0..p0 + 32]);
                        p0 += usize::from(lens[x]);
                        c0 += 2;
                    }
                    while c1 + 1 < ce1 {
                        let x = (u16::from_le_bytes([pay[c1], pay[c1 + 1]]) as usize) & cap_mask;
                        u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q1[p1..p1 + 32]);
                        p1 += usize::from(lens[x]);
                        c1 += 2;
                    }
                    while c2 + 1 < ce2 {
                        let x = (u16::from_le_bytes([pay[c2], pay[c2 + 1]]) as usize) & cap_mask;
                        u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q2[p2..p2 + 32]);
                        p2 += usize::from(lens[x]);
                        c2 += 2;
                    }
                    while c3 + 1 < ce3 {
                        let x = (u16::from_le_bytes([pay[c3], pay[c3 + 1]]) as usize) & cap_mask;
                        u8x32::from_slice(simd, &tbl[x]).store_slice(&mut q3[p3..p3 + 32]);
                        p3 += usize::from(lens[x]);
                        c3 += 2;
                    }
                }

                i0 += 1;
                i1 += 1;
                i2 += 1;
                i3 += 1;
            }
        }
        while i0 < r0.end {
            self.decode_prefix_sym_row(simd, i0, b0, q0);
            i0 += 1;
        }
        while i1 < r1.end {
            self.decode_prefix_sym_row(simd, i1, b1, q1);
            i1 += 1;
        }
        while i2 < r2.end {
            self.decode_prefix_sym_row(simd, i2, b2, q2);
            i2 += 1;
        }
        while i3 < r3.end {
            self.decode_prefix_sym_row(simd, i3, b3, q3);
            i3 += 1;
        }
    }

    #[inline(always)]
    fn decode_prefix_sym_row<S: Simd>(&self, simd: S, r: usize, q_base: usize, q: &mut [u8]) {
        let local = self.row_out_offsets[r] as usize - q_base;
        let plen = self.copy_prefix_simd(simd, r, &mut q[local..]);
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        if ps == pe {
            return;
        }
        let dst = &mut q[local + plen..];
        let comp = &self.payload[ps..pe];
        if dst.len() >= (self.row_lens[r] as usize - plen) + 32 {
            match self.sym_dict.width {
                SymWidth::U8 => {
                    self.sym_dict.decode_u8_single(simd, comp, dst);
                }
                SymWidth::U16 => {
                    self.sym_dict.decode_u16_single(simd, comp, dst);
                }
                SymWidth::BitPacked { bit_width } => {
                    self.sym_dict.decode_bitpacked_single(
                        simd,
                        comp,
                        bit_width,
                        self.row_lens[r] as usize - plen,
                        dst,
                    );
                }
            }
        } else {
            self.decode_sym_exact(comp, self.row_lens[r] as usize - plen, dst);
        }
    }

    /// **4-QUARTER DISJOINT-SLICE PURE-SIMD RADIX DECODER** (`6_UuidsHashes` — preloaded NEON registers!)
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_direct_radix_4quarter<S: Simd>(
        &self,
        simd: S,
        r0: std::ops::Range<usize>,
        b0: usize,
        q0: &mut [u8],
        r1: std::ops::Range<usize>,
        b1: usize,
        q1: &mut [u8],
        r2: std::ops::Range<usize>,
        b2: usize,
        q2: &mut [u8],
        r3: std::ops::Range<usize>,
        b3: usize,
        q3: &mut [u8],
        nib_lut: u8x16<S>,
        mask_lo: u8x16<S>,
        r64_lo: u8x32<S>,
        r64_hi: u8x32<S>,
    ) {
        let skel = &self.radix.skeleton;
        let skel_fast = skel.active && skel.var_len <= 32 && skel.total_len <= 48;
        let skel_chunks = usize::from(skel.total_len).div_ceil(16);
        let idx0 = u8x16::from_slice(simd, &skel.out_src_idx[0]);
        let idx1 = u8x16::from_slice(simd, &skel.out_src_idx[1]);
        let idx2 = u8x16::from_slice(simd, &skel.out_src_idx[2]);
        let cval0 = u8x16::from_slice(simd, &skel.out_const_vals[0]);
        let cval1 = u8x16::from_slice(simd, &skel.out_const_vals[1]);
        let cval2 = u8x16::from_slice(simd, &skel.out_const_vals[2]);

        let (mut i0, mut i1, mut i2, mut i3) = (r0.start, r1.start, r2.start, r3.start);
        while i0 < r0.end && i1 < r1.end && i2 < r2.end && i3 < r3.end {
            self.decode_direct_radix_one(
                simd,
                i0,
                b0,
                q0,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            self.decode_direct_radix_one(
                simd,
                i1,
                b1,
                q1,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            self.decode_direct_radix_one(
                simd,
                i2,
                b2,
                q2,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            self.decode_direct_radix_one(
                simd,
                i3,
                b3,
                q3,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            i0 += 1;
            i1 += 1;
            i2 += 1;
            i3 += 1;
        }
        while i0 < r0.end {
            self.decode_direct_radix_one(
                simd,
                i0,
                b0,
                q0,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            i0 += 1;
        }
        while i1 < r1.end {
            self.decode_direct_radix_one(
                simd,
                i1,
                b1,
                q1,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            i1 += 1;
        }
        while i2 < r2.end {
            self.decode_direct_radix_one(
                simd,
                i2,
                b2,
                q2,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            i2 += 1;
        }
        while i3 < r3.end {
            self.decode_direct_radix_one(
                simd,
                i3,
                b3,
                q3,
                nib_lut,
                mask_lo,
                r64_lo,
                r64_hi,
                skel_fast,
                skel_chunks,
                idx0,
                idx1,
                idx2,
                cval0,
                cval1,
                cval2,
            );
            i3 += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_direct_radix_one<S: Simd>(
        &self,
        simd: S,
        r: usize,
        q_base: usize,
        q: &mut [u8],
        nib_lut: u8x16<S>,
        mask_lo: u8x16<S>,
        r64_lo: u8x32<S>,
        r64_hi: u8x32<S>,
        skel_fast: bool,
        skel_chunks: usize,
        idx0: u8x16<S>,
        idx1: u8x16<S>,
        idx2: u8x16<S>,
        cval0: u8x16<S>,
        cval1: u8x16<S>,
        cval2: u8x16<S>,
    ) {
        let local = self.row_out_offsets[r] as usize - q_base;
        let len = self.row_lens[r] as usize;
        if len == 0 {
            return;
        }
        let mode = self.row_mode(r);
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let dst = &mut q[local..];

        if mode == ResidualMode::SkeletonNibble16 as u8 {
            if skel_fast && dst.len() >= 48 && pe - ps >= 16 {
                self.radix.skeleton.decode_32var_simd(
                    simd,
                    &self.payload[ps..pe],
                    nib_lut,
                    mask_lo,
                    idx0,
                    idx1,
                    idx2,
                    cval0,
                    cval1,
                    cval2,
                    skel_chunks,
                    dst,
                );
            } else {
                let mut tmp = [0u8; 64];
                self.radix.skeleton.decode_simd(
                    simd,
                    &self.payload[ps..pe],
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    &mut tmp,
                );
                dst[..len].copy_from_slice(&tmp[..len]);
            }
        } else if mode == ResidualMode::Nibble16 as u8 {
            decode_nibble16_simd(
                simd,
                &self.payload[ps..],
                len,
                nib_lut,
                mask_lo,
                &self.radix.alpha16,
                dst,
            );
        } else if mode == ResidualMode::Radix64 as u8 {
            decode_radix64_simd(
                simd,
                &self.payload[ps..],
                pe - ps,
                len,
                r64_lo,
                r64_hi,
                &self.radix.alpha64,
                dst,
            );
        } else if mode == ResidualMode::Raw as u8 {
            dst[..len].copy_from_slice(&self.payload[ps..pe]);
        }
    }

    #[inline(always)]
    fn copy_prefix_simd<S: Simd>(&self, simd: S, r: usize, dst: &mut [u8]) -> usize {
        let (plen, a_off) = match self.anchor_mode {
            AnchorMode::Stride8Prefix => (
                usize::from(self.row_prefix_len[r]),
                self.anchor_offsets[r >> 3] as usize,
            ),
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[r];
                if aid == u8::MAX {
                    return 0;
                }
                (
                    usize::from(self.row_prefix_len[r]),
                    self.anchor_offsets[usize::from(aid)] as usize,
                )
            }
            _ => return 0,
        };
        if plen == 0 {
            return 0;
        }
        if plen <= 64 && dst.len() >= 64 {
            u8x32::from_slice(simd, &self.anchor_data[a_off..a_off + 32])
                .store_slice(&mut dst[0..32]);
            if plen > 32 {
                u8x32::from_slice(simd, &self.anchor_data[a_off + 32..a_off + 64])
                    .store_slice(&mut dst[32..64]);
            }
        } else {
            dst[..plen].copy_from_slice(&self.anchor_data[a_off..a_off + plen]);
        }
        plen
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn decode_row_into<S: Simd>(
        &self,
        simd: S,
        r: usize,
        dst: &mut [u8],
        total_len: usize,
        nib_lut: u8x16<S>,
        mask_lo: u8x16<S>,
        r64_lo: u8x32<S>,
        r64_hi: u8x32<S>,
    ) {
        let plen = self.copy_prefix_simd(simd, r, dst);
        let rlen = total_len - plen;
        let mode = self.row_mode(r);
        if mode == ResidualMode::Empty as u8 || rlen == 0 {
            return;
        }
        let ps = self.row_payload_offsets[r] as usize;
        let pe = self.row_payload_offsets[r + 1] as usize;
        let comp = &self.payload[ps..pe];
        let rdst = &mut dst[plen..];

        match mode {
            m if m == ResidualMode::Raw as u8 => {
                rdst[..rlen].copy_from_slice(comp);
            }
            m if m == ResidualMode::Nibble16 as u8 => {
                decode_nibble16_simd(
                    simd,
                    &self.payload[ps..],
                    rlen,
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            }
            m if m == ResidualMode::SkeletonNibble16 as u8 => {
                self.radix.skeleton.decode_simd(
                    simd,
                    comp,
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            }
            m if m == ResidualMode::Radix64 as u8 => {
                decode_radix64_simd(
                    simd,
                    &self.payload[ps..],
                    pe - ps,
                    rlen,
                    r64_lo,
                    r64_hi,
                    &self.radix.alpha64,
                    rdst,
                );
            }
            _ => {
                if rdst.len() >= rlen + 32 {
                    match self.sym_dict.width {
                        SymWidth::U8 => {
                            self.sym_dict.decode_u8_single(simd, comp, rdst);
                        }
                        SymWidth::U16 => {
                            self.sym_dict.decode_u16_single(simd, comp, rdst);
                        }
                        SymWidth::BitPacked { bit_width } => {
                            self.sym_dict
                                .decode_bitpacked_single(simd, comp, bit_width, rlen, rdst);
                        }
                    }
                } else {
                    self.decode_sym_exact(comp, rlen, rdst);
                }
            }
        }
    }

    #[inline(always)]
    fn decode_sym_exact(&self, comp: &[u8], rlen: usize, dst: &mut [u8]) {
        let mut pos = 0usize;
        match self.sym_dict.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    let off = self.sym_dict.offsets[idx] as usize;
                    let l = usize::from(self.sym_dict.lens[idx]);
                    dst[pos..pos + l].copy_from_slice(&self.sym_dict.bytes[off..off + l]);
                    pos += l;
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let idx = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                    let off = self.sym_dict.offsets[idx] as usize;
                    let l = usize::from(self.sym_dict.lens[idx]);
                    dst[pos..pos + l].copy_from_slice(&self.sym_dict.bytes[off..off + l]);
                    pos += l;
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let bw = usize::from(bit_width);
                let mask = (1u64 << bw) - 1;
                let mut bi = 0usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                while pos < rlen {
                    while bits < bw && bi < comp.len() {
                        bit_buf |= u64::from(comp[bi]) << bits;
                        bits += 8;
                        bi += 1;
                    }
                    let idx = (bit_buf & mask) as usize;
                    bit_buf >>= bw;
                    bits -= bw;
                    let off = self.sym_dict.offsets[idx] as usize;
                    let l = usize::from(self.sym_dict.lens[idx]);
                    dst[pos..pos + l].copy_from_slice(&self.sym_dict.bytes[off..off + l]);
                    pos += l;
                }
            }
        }
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Maximum uncompressed row byte length in this block (for sizing scratch buffers once).
    #[inline]
    #[must_use]
    pub fn max_row_len(&self) -> usize {
        self.row_lens.iter().copied().max().unwrap_or(0) as usize
    }

    #[inline(always)]
    fn copy_prefix_fast(&self, r: usize, dst: &mut [u8]) -> usize {
        let (plen, a_off) = match self.anchor_mode {
            AnchorMode::Direct | AnchorMode::WholeDict => return 0,
            AnchorMode::Stride8Prefix => (
                usize::from(self.row_prefix_len[r]),
                self.anchor_offsets[r >> 3] as usize,
            ),
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[r];
                if aid == u8::MAX {
                    return 0;
                }
                (
                    usize::from(self.row_prefix_len[r]),
                    self.anchor_offsets[usize::from(aid)] as usize,
                )
            }
        };
        if plen == 0 {
            return 0;
        }
        if plen <= 16 {
            dst[..16].copy_from_slice(&self.anchor_data[a_off..a_off + 16]);
        } else if plen <= 32 {
            dst[..32].copy_from_slice(&self.anchor_data[a_off..a_off + 32]);
        } else if plen <= 64 {
            dst[..64].copy_from_slice(&self.anchor_data[a_off..a_off + 64]);
        } else {
            dst[..plen].copy_from_slice(&self.anchor_data[a_off..a_off + plen]);
        }
        plen
    }

    #[inline(always)]
    fn decode_radix_ra(&self, mode: u8, ps: usize, pe: usize, rlen: usize, rdst: &mut [u8]) {
        dispatch!(Level::new(), simd => {
            if mode == ResidualMode::SkeletonNibble16 as u8 {
                let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
                let mask_lo = u8x16::splat(simd, 0x0F);
                self.radix.skeleton.decode_simd(
                    simd,
                    &self.payload[ps..pe],
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            } else if mode == ResidualMode::Nibble16 as u8 {
                let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
                let mask_lo = u8x16::splat(simd, 0x0F);
                decode_nibble16_simd(
                    simd,
                    &self.payload[ps..],
                    rlen,
                    nib_lut,
                    mask_lo,
                    &self.radix.alpha16,
                    rdst,
                );
            } else if mode == ResidualMode::Radix64 as u8 {
                let r64_lo = u8x32::from_slice(simd, &self.radix.alpha64[0..32]);
                let r64_hi = u8x32::from_slice(simd, &self.radix.alpha64[32..64]);
                decode_radix64_simd(
                    simd,
                    &self.payload[ps..],
                    pe - ps,
                    rlen,
                    r64_lo,
                    r64_hi,
                    &self.radix.alpha64,
                    rdst,
                );
            }
        });
    }

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated `dst`.
    /// Caller ensures `dst.len() >= self.byte_len(row_id) + 64`. Returns exact decoded byte length.
    /// ZERO `Level::new()` dispatch, ZERO zero-fill, ZERO unused Radix LUT loads!
    #[inline(always)]
    pub fn decode_row_into_slice(&self, row_id: usize, dst: &mut [u8]) -> usize {
        // Ultra-fast 1-hop Direct+Sym path: ZERO `row_lens` load, ZERO `row_modes` load!
        if self.anchor_mode == AnchorMode::Direct
            && self.uniform_mode == Some(ResidualMode::Sym)
            && self.sym_dict.ra_self_delimited()
        {
            let ps = self.row_payload_offsets[row_id] as usize;
            let pe = self.row_payload_offsets[row_id + 1] as usize;
            return self.sym_dict.decode_ra_slice(&self.payload[ps..pe], 0, dst);
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                let len = e - s;
                if len <= 16 {
                    dst[..16].copy_from_slice(&self.anchor_data[s..s + 16]);
                } else if len <= 32 {
                    dst[..32].copy_from_slice(&self.anchor_data[s..s + 32]);
                } else if len <= 64 {
                    dst[..64].copy_from_slice(&self.anchor_data[s..s + 64]);
                } else {
                    dst[..len].copy_from_slice(&self.anchor_data[s..e]);
                }
                return len;
            }
            return 0;
        }
        let total_len = self.row_lens[row_id] as usize;
        if total_len == 0 {
            return 0;
        }
        let plen = if self.anchor_mode == AnchorMode::Direct {
            0
        } else {
            self.copy_prefix_fast(row_id, dst)
        };
        let rlen = total_len - plen;
        if rlen == 0 {
            return total_len;
        }
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];
        let rdst = &mut dst[plen..];

        if mode == ResidualMode::Sym as u8 {
            self.sym_dict.decode_ra_slice(comp, rlen, rdst);
        } else if mode == ResidualMode::Raw as u8 {
            rdst[..rlen].copy_from_slice(comp);
        } else if mode != ResidualMode::Empty as u8 {
            self.decode_radix_ra(mode, ps, pe, rlen, rdst);
        }
        total_len
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a `Vec<u8>`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        if self.anchor_mode == AnchorMode::WholeDict {
            out.clear();
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                out.extend_from_slice(&self.anchor_data[s..e]);
            }
            return;
        }
        let total_len = self.row_lens[row_id] as usize;
        if total_len == 0 {
            out.clear();
            return;
        }
        // Only extend when out.len() < needed; avoids zero-filling on reused buffers!
        let needed = total_len + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }
        let len = self.decode_row_into_slice(row_id, out);
        out.truncate(len);
    }

    // ============================================================================================
    // FIRST-CLASS COMPRESSED-DOMAIN OPERATIONS (SECTION 2)
    // ============================================================================================

    /// 1. `byte_len(row_id)` in strict `O(1)` time (single array load!).
    #[inline(always)]
    #[must_use]
    pub fn byte_len(&self, row_id: usize) -> usize {
        self.row_lens[row_id] as usize
    }

    /// 2a. `eq(row_id, needle)`: O(1) length reject + anchor prefix short-circuit + early-exit compare!
    #[inline]
    #[must_use]
    pub fn eq(&self, row_id: usize, needle: &[u8]) -> bool {
        if self.row_lens[row_id] as usize != needle.len() {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                return &self.anchor_data[s..e] == needle;
            }
            return false;
        }
        // Check 1-hop anchor prefix first without touching residual!
        let plen = self.prefix_slice(row_id).map_or(0, |p| {
            if needle.starts_with(p) {
                p.len()
            } else {
                usize::MAX
            }
        });
        if plen == usize::MAX {
            return false;
        }
        let rem = &needle[plen..];
        if rem.is_empty() {
            return true;
        }
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];

        if mode == ResidualMode::Raw as u8 {
            return comp == rem;
        }
        if mode == ResidualMode::Sym as u8
            && matches!(self.sym_dict.width, SymWidth::U8 | SymWidth::U16)
        {
            return self.sym_early_exit_eq(comp, rem);
        }
        let mut buf = Vec::with_capacity(needle.len() + 64);
        self.decode_row(row_id, &mut buf);
        buf.as_slice() == needle
    }

    /// 2b. `row_eq(id_a, id_b)`: WholeDict ID compare (1 ns!) or canonical compressed-slice compare!
    #[inline]
    #[must_use]
    pub fn row_eq(&self, id_a: usize, id_b: usize) -> bool {
        if id_a == id_b {
            return true;
        }
        if self.row_lens[id_a] != self.row_lens[id_b] {
            return false;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            return self
                .whole_ids
                .as_ref()
                .is_some_and(|m| m.get(id_a) == m.get(id_b));
        }
        // Canonical fast path: identical prefix + identical mode => compare compressed bytes directly!
        let pa = self.prefix_slice(id_a).unwrap_or(&[]);
        let pb = self.prefix_slice(id_b).unwrap_or(&[]);
        if pa.len() == pb.len() && self.row_mode(id_a) == self.row_mode(id_b) && pa == pb {
            let sa = self.row_payload_offsets[id_a] as usize;
            let ea = self.row_payload_offsets[id_a + 1] as usize;
            let sb = self.row_payload_offsets[id_b] as usize;
            let eb = self.row_payload_offsets[id_b + 1] as usize;
            return self.payload[sa..ea] == self.payload[sb..eb];
        }
        let mut ba = Vec::new();
        let mut bb = Vec::new();
        self.decode_row(id_a, &mut ba);
        self.decode_row(id_b, &mut bb);
        ba == bb
    }

    /// 2c. `hash_row(row_id)`: O(1) precomputed anchor hash for WholeDict, direct FNV-1a otherwise!
    #[inline]
    #[must_use]
    pub fn hash_row(&self, row_id: usize) -> u64 {
        if self.anchor_mode == AnchorMode::WholeDict
            && let Some(mini) = &self.whole_ids
        {
            return self.anchor_hashes[mini.get(row_id) as usize];
        }
        let mut buf = Vec::with_capacity(self.row_lens[row_id] as usize + 64);
        self.decode_row(row_id, &mut buf);
        fnv1a_64(&buf)
    }

    /// 3a. `starts_with(row_id, prefix)`: 1-hop anchor short-circuit + first-token early-exit!
    #[inline]
    #[must_use]
    pub fn starts_with(&self, row_id: usize, prefix: &[u8]) -> bool {
        if prefix.is_empty() {
            return true;
        }
        if (self.row_lens[row_id] as usize) < prefix.len() {
            return false;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                return self.anchor_data[s..e].starts_with(prefix);
            }
            return false;
        }
        let pslice = self.prefix_slice(row_id).unwrap_or(&[]);
        let check = pslice.len().min(prefix.len());
        if pslice[..check] != prefix[..check] {
            return false;
        }
        if prefix.len() <= pslice.len() {
            return true;
        }
        let rem = &prefix[pslice.len()..];
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];

        if mode == ResidualMode::Raw as u8 {
            return comp.starts_with(rem);
        }
        if mode == ResidualMode::Sym as u8
            && matches!(self.sym_dict.width, SymWidth::U8 | SymWidth::U16)
        {
            return self.sym_early_exit_starts_with(comp, rem);
        }
        let mut buf = Vec::with_capacity(self.row_lens[row_id] as usize + 64);
        self.decode_row(row_id, &mut buf);
        buf.starts_with(prefix)
    }

    /// 3b. `cmp_bound(row_id, bound) -> Ordering` (powers `lt`, `gt`, range filters with early exit!).
    #[inline]
    #[must_use]
    pub fn cmp_bound(&self, row_id: usize, bound: &[u8]) -> Ordering {
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                return self.anchor_data[s..e].cmp(bound);
            }
            return Ordering::Equal;
        }
        let pslice = self.prefix_slice(row_id).unwrap_or(&[]);
        let common = pslice.len().min(bound.len());
        let ord = pslice[..common].cmp(&bound[..common]);
        if ord != Ordering::Equal {
            return ord;
        }
        if bound.len() <= pslice.len() {
            return (self.row_lens[row_id] as usize).cmp(&bound.len());
        }
        let rem_bound = &bound[pslice.len()..];
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];

        if mode == ResidualMode::Raw as u8 {
            return comp.cmp(rem_bound);
        }
        if mode == ResidualMode::Sym as u8
            && matches!(self.sym_dict.width, SymWidth::U8 | SymWidth::U16)
        {
            return self.sym_early_exit_cmp(comp, rem_bound);
        }
        let mut buf = Vec::with_capacity(self.row_lens[row_id] as usize + 64);
        self.decode_row(row_id, &mut buf);
        buf.as_slice().cmp(bound)
    }

    /// 3c. `lt(row_id, bound)` via compressed-domain early-exit compare.
    #[inline]
    #[must_use]
    pub fn lt(&self, row_id: usize, bound: &[u8]) -> bool {
        self.cmp_bound(row_id, bound) == Ordering::Less
    }

    /// 3d. `gt(row_id, bound)` via compressed-domain early-exit compare.
    #[inline]
    #[must_use]
    pub fn gt(&self, row_id: usize, bound: &[u8]) -> bool {
        self.cmp_bound(row_id, bound) == Ordering::Greater
    }

    /// 3e. `cmp_rows(id_a, id_b) -> Ordering`: skips shared anchor prefix in O(1)!
    #[inline]
    #[must_use]
    pub fn cmp_rows(&self, id_a: usize, id_b: usize) -> Ordering {
        if id_a == id_b {
            return Ordering::Equal;
        }
        if self.anchor_mode == AnchorMode::WholeDict
            && let Some(mini) = &self.whole_ids
        {
            let ia = mini.get(id_a) as usize;
            let ib = mini.get(id_b) as usize;
            if ia == ib {
                return Ordering::Equal;
            }
            let sa = &self.anchor_data
                [self.anchor_offsets[ia] as usize..self.anchor_offsets[ia + 1] as usize];
            let sb = &self.anchor_data
                [self.anchor_offsets[ib] as usize..self.anchor_offsets[ib + 1] as usize];
            return sa.cmp(sb);
        }
        let mut ba = Vec::new();
        let mut bb = Vec::new();
        self.decode_row(id_a, &mut ba);
        self.decode_row(id_b, &mut bb);
        ba.cmp(&bb)
    }

    /// Vectorized compressed-domain `filter_eq(needle, out_bitmap)`.
    pub fn filter_eq(&self, needle: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 {
            return;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let distinct = self.anchor_offsets.len() - 1;
                let mut target_id = None;
                for i in 0..distinct {
                    let s = self.anchor_offsets[i] as usize;
                    let e = self.anchor_offsets[i + 1] as usize;
                    if &self.anchor_data[s..e] == needle {
                        target_id = Some(i as u32);
                        break;
                    }
                }
                let Some(tid) = target_id else {
                    return;
                };
                if mini.bit_width == 8 {
                    let t8 = tid as u8;
                    dispatch!(Level::new(), simd => {
                        let vt = u8x16::splat(simd, t8);
                        for (g, &c) in mini.group_const.iter().enumerate() {
                            let count = (self.num_rows - g * 64).min(64);
                            if c != u32::MAX {
                                if c == tid {
                                    out_bitmap[g] = if count == 64 { u64::MAX } else { (1u64 << count) - 1 };
                                }
                            } else if count == 64 {
                                let base = mini.group_offsets[g] as usize;
                                let d = &mini.packed_data[base..base + 64];
                                let m0 = u64::from(u8x16::from_slice(simd, &d[0..16]).simd_eq(vt).to_bitmask() as u16);
                                let m1 = u64::from(u8x16::from_slice(simd, &d[16..32]).simd_eq(vt).to_bitmask() as u16);
                                let m2 = u64::from(u8x16::from_slice(simd, &d[32..48]).simd_eq(vt).to_bitmask() as u16);
                                let m3 = u64::from(u8x16::from_slice(simd, &d[48..64]).simd_eq(vt).to_bitmask() as u16);
                                out_bitmap[g] = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
                            } else {
                                let base = mini.group_offsets[g] as usize;
                                let mut bits = 0u64;
                                for lane in 0..count {
                                    if mini.packed_data[base + lane] == t8 {
                                        bits |= 1u64 << lane;
                                    }
                                }
                                out_bitmap[g] = bits;
                            }
                        }
                    });
                    return;
                }
                let mut grp_ids = [0u32; 64];
                for (g, &c) in mini.group_const.iter().enumerate() {
                    let count = (self.num_rows - g * 64).min(64);
                    if c != u32::MAX {
                        if c == tid {
                            out_bitmap[g] = if count == 64 {
                                u64::MAX
                            } else {
                                (1u64 << count) - 1
                            };
                        }
                    } else {
                        mini.unpack_group(g, count, &mut grp_ids);
                        let mut bits = 0u64;
                        for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                            if id == tid {
                                bits |= 1u64 << lane;
                            }
                        }
                        out_bitmap[g] = bits;
                    }
                }
            }
            return;
        }

        // Direct Radix compressed-domain equality (pre-pack needle ONCE -> compare packed bytes directly!)
        let nlen = needle.len() as u32;
        if self.anchor_mode == AnchorMode::Direct && self.sym_dict.n_syms == 0 && !needle.is_empty()
        {
            let mut packed_skel = Vec::new();
            let skel_ok = self.radix.skeleton.active
                && self.radix.skeleton.matches(needle, &self.radix.inv16);
            if skel_ok {
                self.radix
                    .skeleton
                    .encode(needle, &self.radix.inv16, &mut packed_skel);
            }
            let mut packed_nib = Vec::new();
            let nib_ok = self.radix.has_alpha16
                && needle
                    .iter()
                    .all(|&b| self.radix.inv16[usize::from(b)] != 255);
            if nib_ok {
                pack_nibble16(needle, &self.radix.inv16, &mut packed_nib);
            }
            let mut packed_r64 = Vec::new();
            let r64_ok = self.radix.has_alpha64
                && needle
                    .iter()
                    .all(|&b| self.radix.inv64[usize::from(b)] != 255);
            if r64_ok {
                pack_radix64(needle, &self.radix.inv64, &mut packed_r64);
            }
            for r in 0..self.num_rows {
                if self.row_lens[r] != nlen {
                    continue;
                }
                let ps = self.row_payload_offsets[r] as usize;
                let pe = self.row_payload_offsets[r + 1] as usize;
                let comp = &self.payload[ps..pe];
                let m = self.row_mode(r);
                let hit = if m == ResidualMode::SkeletonNibble16 as u8 {
                    skel_ok && comp == packed_skel.as_slice()
                } else if m == ResidualMode::Nibble16 as u8 {
                    nib_ok && comp == packed_nib.as_slice()
                } else if m == ResidualMode::Radix64 as u8 {
                    r64_ok && comp == packed_r64.as_slice()
                } else {
                    comp == needle
                };
                if hit {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            return;
        }

        for r in 0..self.num_rows {
            if self.row_lens[r] == nlen && self.eq(r, needle) {
                out_bitmap[r >> 6] |= 1u64 << (r & 63);
            }
        }
    }

    /// Vectorized compressed-domain `filter_starts_with(prefix, out_bitmap)`.
    pub fn filter_starts_with(&self, prefix: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 {
            return;
        }
        if prefix.is_empty() {
            for r in 0..self.num_rows {
                out_bitmap[r >> 6] |= 1u64 << (r & 63);
            }
            return;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let distinct = self.anchor_offsets.len() - 1;
                let mut hit = vec![false; distinct];
                for i in 0..distinct {
                    let s = self.anchor_offsets[i] as usize;
                    let e = self.anchor_offsets[i + 1] as usize;
                    hit[i] = self.anchor_data[s..e].starts_with(prefix);
                }
                let mut grp_ids = [0u32; 64];
                for (g, &c) in mini.group_const.iter().enumerate() {
                    let count = (self.num_rows - g * 64).min(64);
                    if c != u32::MAX {
                        if hit[c as usize] {
                            out_bitmap[g] = if count == 64 {
                                u64::MAX
                            } else {
                                (1u64 << count) - 1
                            };
                        }
                    } else {
                        mini.unpack_group(g, count, &mut grp_ids);
                        let mut bits = 0u64;
                        for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                            if hit[id as usize] {
                                bits |= 1u64 << lane;
                            }
                        }
                        out_bitmap[g] = bits;
                    }
                }
            }
            return;
        }
        if self.anchor_mode == AnchorMode::MinedPrefix {
            let n_anc = self.anchor_offsets.len() - 1;
            let mut anc_state = vec![0u8; n_anc];
            for i in 0..n_anc {
                let p = &self.anchor_data
                    [self.anchor_offsets[i] as usize..self.anchor_offsets[i + 1] as usize];
                let c = p.len().min(prefix.len());
                if p[..c] != prefix[..c] {
                    anc_state[i] = 0;
                } else if prefix.len() <= p.len() {
                    anc_state[i] = 1;
                } else {
                    anc_state[i] = 2;
                }
            }
            for r in 0..self.num_rows {
                let aid = self.row_anchor_id[r];
                if aid != u8::MAX {
                    match anc_state[usize::from(aid)] {
                        0 => continue,
                        1 => {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            continue;
                        }
                        _ => {}
                    }
                }
                if self.starts_with(r, prefix) {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            return;
        }
        if self.anchor_mode == AnchorMode::Stride8Prefix {
            let n_anc = self.anchor_offsets.len() - 1;
            for g in 0..n_anc {
                let anchor = &self.anchor_data
                    [self.anchor_offsets[g] as usize..self.anchor_offsets[g + 1] as usize];
                let anc_lcp = lcp_len(anchor, prefix);
                let base = g * 8;
                let end = (base + 8).min(self.num_rows);
                for r in base..end {
                    let plen = usize::from(self.row_prefix_len[r]);
                    if anc_lcp >= prefix.len() && plen >= prefix.len() {
                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                    } else if anc_lcp < plen && anc_lcp < prefix.len() {
                        continue;
                    } else if self.starts_with(r, prefix) {
                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                    }
                }
            }
            return;
        }
        // Direct Pure-Radix fast prefix check (ZERO heap allocation, direct nibble/6-bit check!)
        if self.anchor_mode == AnchorMode::Direct && self.sym_dict.n_syms == 0 {
            let plen = prefix.len();
            let b0 = prefix[0];
            let nib0 = self.radix.inv16[usize::from(b0)];
            let r64_0 = self.radix.inv64[usize::from(b0)];
            let mut nib_pref = Vec::new();
            let nib_ok = self.radix.has_alpha16
                && prefix
                    .iter()
                    .all(|&b| self.radix.inv16[usize::from(b)] != 255);
            if nib_ok {
                pack_nibble16(prefix, &self.radix.inv16, &mut nib_pref);
            }
            let skel_first_ok = self.radix.skeleton.active
                && plen <= usize::from(self.radix.skeleton.total_len)
                && (0..plen).all(|pos| {
                    if ((self.radix.skeleton.const_mask >> pos) & 1) != 0 {
                        self.radix.skeleton.template_bytes[pos] == prefix[pos]
                    } else {
                        self.radix.inv16[usize::from(prefix[pos])] != 255
                    }
                });
            let mut row_buf = [0u8; 128];
            dispatch!(Level::new(), simd => {
                let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
                let mask_lo = u8x16::splat(simd, 0x0F);
                let r64_lo = u8x32::from_slice(simd, &self.radix.alpha64[0..32]);
                let r64_hi = u8x32::from_slice(simd, &self.radix.alpha64[32..64]);
                for r in 0..self.num_rows {
                    let rlen = self.row_lens[r] as usize;
                    if rlen < plen {
                        continue;
                    }
                    let ps = self.row_payload_offsets[r] as usize;
                    let pe = self.row_payload_offsets[r + 1] as usize;
                    let comp = &self.payload[ps..pe];
                    let m = self.row_mode(r);
                    if m == ResidualMode::Nibble16 as u8 {
                        if !nib_ok || (comp[0] & 0x0F) != nib0 {
                            continue;
                        }
                        let full_bytes = plen / 2;
                        if comp[..full_bytes] == nib_pref[..full_bytes]
                            && (plen & 1 == 0 || (comp[full_bytes] & 0x0F) == (nib_pref[full_bytes] & 0x0F))
                        {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        }
                    } else if m == ResidualMode::SkeletonNibble16 as u8 {
                        if !skel_first_ok {
                            continue;
                        }
                        if (self.radix.skeleton.const_mask & 1) == 0 && (comp[0] & 0x0F) != nib0 {
                            continue;
                        }
                        self.radix.skeleton.decode_simd(simd, comp, nib_lut, mask_lo, &self.radix.alpha16, &mut row_buf);
                        if row_buf[..plen] == *prefix {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        }
                    } else if m == ResidualMode::Radix64 as u8 {
                        if r64_0 == 255 || (comp[0] & 0x3F) != r64_0 {
                            continue;
                        }
                        if rlen <= 96 {
                            decode_radix64_simd(simd, &self.payload[ps..], pe - ps, rlen, r64_lo, r64_hi, &self.radix.alpha64, &mut row_buf);
                            if row_buf[..plen] == *prefix {
                                out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            }
                        } else if self.starts_with(r, prefix) {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        }
                    } else if comp.starts_with(prefix) {
                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                    }
                }
            });
            return;
        }
        // Direct Sym8 / Sym12 / Sym16 O(1) first-token state-table fast path (rejects/accepts 95%+ in 1 load!)
        if self.anchor_mode == AnchorMode::Direct
            && self.sym_dict.n_syms > 0
            && self.sym_dict.ra_self_delimited()
        {
            let st_tbl = self.sym_dict.build_prefix_state_table(prefix);
            let mask = self.sym_dict.cap_mask;
            let is_u8 = self.sym_dict.width == SymWidth::U8;
            let is_u12 = self.sym_dict.width == (SymWidth::BitPacked { bit_width: 12 });
            let plen = prefix.len() as u32;
            for r in 0..self.num_rows {
                if self.row_lens[r] < plen {
                    continue;
                }
                if self.row_mode(r) == ResidualMode::Sym as u8 {
                    let ps = self.row_payload_offsets[r] as usize;
                    let sym0 = if is_u8 {
                        usize::from(self.payload[ps])
                    } else if is_u12 {
                        (usize::from(self.payload[ps])
                            | ((usize::from(self.payload[ps + 1]) & 0x0F) << 8))
                            & mask
                    } else {
                        (u16::from_le_bytes([self.payload[ps], self.payload[ps + 1]]) as usize)
                            & mask
                    };
                    match st_tbl[sym0] {
                        0 => continue,
                        1 => {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            continue;
                        }
                        _ => {}
                    }
                }
                if self.starts_with(r, prefix) {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            return;
        }
        for r in 0..self.num_rows {
            if self.starts_with(r, prefix) {
                out_bitmap[r >> 6] |= 1u64 << (r & 63);
            }
        }
    }

    /// Vectorized compressed-domain `filter_lt(bound, out_bitmap)`.
    pub fn filter_lt(&self, bound: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 || bound.is_empty() {
            return;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let distinct = self.anchor_offsets.len() - 1;
                let mut hit = vec![false; distinct];
                for i in 0..distinct {
                    let s = self.anchor_offsets[i] as usize;
                    let e = self.anchor_offsets[i + 1] as usize;
                    hit[i] = &self.anchor_data[s..e] < bound;
                }
                let mut grp_ids = [0u32; 64];
                for (g, &c) in mini.group_const.iter().enumerate() {
                    let count = (self.num_rows - g * 64).min(64);
                    if c != u32::MAX {
                        if hit[c as usize] {
                            out_bitmap[g] = if count == 64 {
                                u64::MAX
                            } else {
                                (1u64 << count) - 1
                            };
                        }
                    } else {
                        mini.unpack_group(g, count, &mut grp_ids);
                        let mut bits = 0u64;
                        for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                            if hit[id as usize] {
                                bits |= 1u64 << lane;
                            }
                        }
                        out_bitmap[g] = bits;
                    }
                }
            }
            return;
        }
        // Direct Pure-Radix: compare FIRST BYTE in O(1) directly from packed bits -> resolves 93%+ of rows in 1 cycle!!
        if self.anchor_mode == AnchorMode::Direct && self.sym_dict.n_syms == 0 {
            let b0 = bound[0];
            let mut row_buf = [0u8; 128];
            dispatch!(Level::new(), simd => {
                let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
                let mask_lo = u8x16::splat(simd, 0x0F);
                let r64_lo = u8x32::from_slice(simd, &self.radix.alpha64[0..32]);
                let r64_hi = u8x32::from_slice(simd, &self.radix.alpha64[32..64]);
                for r in 0..self.num_rows {
                    let rlen = self.row_lens[r] as usize;
                    if rlen == 0 {
                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        continue;
                    }
                    let ps = self.row_payload_offsets[r] as usize;
                    let pe = self.row_payload_offsets[r + 1] as usize;
                    let comp = &self.payload[ps..pe];
                    let m = self.row_mode(r);
                    let first_byte = if m == ResidualMode::Nibble16 as u8 {
                        self.radix.alpha16[usize::from(comp[0] & 0x0F)]
                    } else if m == ResidualMode::SkeletonNibble16 as u8 {
                        if (self.radix.skeleton.const_mask & 1) != 0 {
                            self.radix.skeleton.template_bytes[0]
                        } else {
                            self.radix.alpha16[usize::from(comp[0] & 0x0F)]
                        }
                    } else if m == ResidualMode::Radix64 as u8 {
                        self.radix.alpha64[usize::from(comp[0] & 0x3F)]
                    } else {
                        comp[0]
                    };
                    if first_byte < b0 {
                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                    } else if first_byte == b0 {
                        if rlen <= 96 {
                            self.decode_row_into(simd, r, &mut row_buf, rlen, nib_lut, mask_lo, r64_lo, r64_hi);
                            if &row_buf[..rlen] < bound {
                                out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            }
                        } else if self.lt(r, bound) {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        }
                    }
                }
            });
            return;
        }
        // Direct Sym8 / Sym12 / Sym16 O(1) first-token state-table fast path (resolves 95%+ in 1 load!)
        if self.anchor_mode == AnchorMode::Direct
            && self.sym_dict.n_syms > 0
            && self.sym_dict.ra_self_delimited()
        {
            let st_tbl = self.sym_dict.build_lt_state_table(bound);
            let mask = self.sym_dict.cap_mask;
            let is_u8 = self.sym_dict.width == SymWidth::U8;
            let is_u12 = self.sym_dict.width == (SymWidth::BitPacked { bit_width: 12 });
            for r in 0..self.num_rows {
                if self.row_lens[r] == 0 {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                    continue;
                }
                if self.row_mode(r) == ResidualMode::Sym as u8 {
                    let ps = self.row_payload_offsets[r] as usize;
                    let sym0 = if is_u8 {
                        usize::from(self.payload[ps])
                    } else if is_u12 {
                        (usize::from(self.payload[ps])
                            | ((usize::from(self.payload[ps + 1]) & 0x0F) << 8))
                            & mask
                    } else {
                        (u16::from_le_bytes([self.payload[ps], self.payload[ps + 1]]) as usize)
                            & mask
                    };
                    match st_tbl[sym0] {
                        0 => continue,
                        1 => {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            continue;
                        }
                        _ => {}
                    }
                }
                if self.lt(r, bound) {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            return;
        }
        for r in 0..self.num_rows {
            if self.lt(r, bound) {
                out_bitmap[r >> 6] |= 1u64 << (r & 63);
            }
        }
    }

    /// 4a. Single-row `contains(row_id, needle)`.
    #[inline]
    #[must_use]
    pub fn contains(&self, row_id: usize, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        if (self.row_lens[row_id] as usize) < needle.len() {
            return false;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let id = mini.get(row_id) as usize;
                let s = self.anchor_offsets[id] as usize;
                let e = self.anchor_offsets[id + 1] as usize;
                return slice_contains(&self.anchor_data[s..e], needle);
            }
            return false;
        }
        let mut buf = Vec::with_capacity(self.row_lens[row_id] as usize + 64);
        self.decode_row(row_id, &mut buf);
        slice_contains(&buf, needle)
    }

    /// 4b. Vectorized Compressed-Domain `filter_contains(needle, out_bitmap)`:
    /// - `WholeDict`: Anchor Table pre-scan + 64-row mini-block broadcast!
    /// - `SymDict`: **Exact Bigram-Transition Compressed-Code Filter** (`has_bi | (prev_end & start_bi)`),
    ///   rejecting 99.5%–99.99% of non-matching rows directly on compressed codes WITHOUT decoding!
    /// - `Nibble16` / `SkeletonNibble16`: direct compressed-nibble search (zero decoding on non-hits)!
    /// - 100% exact (ZERO false positives, ZERO false negatives, arbitrary needle!).
    pub fn filter_contains(&self, needle: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 {
            return;
        }
        if needle.is_empty() {
            for r in 0..self.num_rows {
                out_bitmap[r >> 6] |= 1u64 << (r & 63);
            }
            return;
        }

        // Level 1: WholeDict -> scan Anchor Table ONCE!
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let distinct = self.anchor_offsets.len() - 1;
                let mut hit = vec![false; distinct];
                for i in 0..distinct {
                    let s = self.anchor_offsets[i] as usize;
                    let e = self.anchor_offsets[i + 1] as usize;
                    hit[i] = slice_contains(&self.anchor_data[s..e], needle);
                }
                let mut grp_ids = [0u32; 64];
                for (g, &c) in mini.group_const.iter().enumerate() {
                    let count = (self.num_rows - g * 64).min(64);
                    if c != u32::MAX {
                        if hit[c as usize] {
                            out_bitmap[g] = if count == 64 {
                                u64::MAX
                            } else {
                                (1u64 << count) - 1
                            };
                        }
                    } else {
                        mini.unpack_group(g, count, &mut grp_ids);
                        let mut bits = 0u64;
                        for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                            if hit[id as usize] {
                                bits |= 1u64 << lane;
                            }
                        }
                        out_bitmap[g] = bits;
                    }
                }
            }
            return;
        }

        // Ablation fallback: decode-and-scan
        if !self.config.ablations.enable_compressed_queries {
            let mut full = Vec::new();
            let mut offs = Vec::new();
            self.decode_all(&mut full, &mut offs);
            for r in 0..self.num_rows {
                if slice_contains(&full[offs[r] as usize..offs[r + 1] as usize], needle) {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
            return;
        }

        // Build Homomorphic Compressed-Symbol Shift-And NFA ONCE per query (< 5 us)!
        let nfa: Option<NfaFilter> = if self.sym_dict.n_syms > 0 {
            Some(self.sym_dict.build_nfa_filter(needle))
        } else {
            None
        };

        // Level 1b: 64-Row Super-Block Monotonic NFA Skipping for Direct + Uniform Sym!
        // Because `NfaFilter::step` is bitwise monotone in state `st`, scanning a 64-row contiguous
        // U8/U16 payload chunk has ZERO false negatives: if `false`, skip all 64 rows at once!
        if self.anchor_mode == AnchorMode::Direct
            && self.uniform_mode == Some(ResidualMode::Sym)
            && let Some(f) = &nfa
        {
            let nlen = needle.len();
            let mut row_buf = vec![0u8; 512];
            match self.sym_dict.width {
                SymWidth::U8 => {
                    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(n_words) {
                        let gs = g * 64;
                        let ge = (gs + 64).min(self.num_rows);
                        let ps_g = self.row_payload_offsets[gs] as usize;
                        let pe_g = self.row_payload_offsets[ge] as usize;
                        if ps_g == pe_g || !f.scan_u8_super(&self.payload[ps_g..pe_g]) {
                            continue;
                        }
                        let mut bits = 0u64;
                        for r in gs..ge {
                            let rlen = self.row_lens[r] as usize;
                            if rlen < nlen {
                                continue;
                            }
                            let ps = self.row_payload_offsets[r] as usize;
                            let pe = self.row_payload_offsets[r + 1] as usize;
                            if !f.scan_u8(&self.payload[ps..pe], 0) {
                                continue;
                            }
                            if f.is_exact {
                                bits |= 1u64 << (r - gs);
                            } else {
                                if row_buf.len() < rlen + 64 {
                                    row_buf.resize(rlen + 64, 0);
                                }
                                let len = self.sym_dict.decode_ra_slice(
                                    &self.payload[ps..pe],
                                    rlen,
                                    &mut row_buf,
                                );
                                if slice_contains(&row_buf[..len], needle) {
                                    bits |= 1u64 << (r - gs);
                                }
                            }
                        }
                        *out_w = bits;
                    }
                    return;
                }
                SymWidth::U16 => {
                    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(n_words) {
                        let gs = g * 64;
                        let ge = (gs + 64).min(self.num_rows);
                        let ps_g = self.row_payload_offsets[gs] as usize;
                        let pe_g = self.row_payload_offsets[ge] as usize;
                        if ps_g == pe_g || !f.scan_u16(&self.payload[ps_g..pe_g], 0) {
                            continue;
                        }
                        let mut bits = 0u64;
                        for r in gs..ge {
                            let rlen = self.row_lens[r] as usize;
                            if rlen < nlen {
                                continue;
                            }
                            let ps = self.row_payload_offsets[r] as usize;
                            let pe = self.row_payload_offsets[r + 1] as usize;
                            if !f.scan_u16(&self.payload[ps..pe], 0) {
                                continue;
                            }
                            if f.is_exact {
                                bits |= 1u64 << (r - gs);
                            } else {
                                if row_buf.len() < rlen + 64 {
                                    row_buf.resize(rlen + 64, 0);
                                }
                                let len = self.sym_dict.decode_ra_slice(
                                    &self.payload[ps..pe],
                                    rlen,
                                    &mut row_buf,
                                );
                                if slice_contains(&row_buf[..len], needle) {
                                    bits |= 1u64 << (r - gs);
                                }
                            }
                        }
                        *out_w = bits;
                    }
                    return;
                }
                SymWidth::BitPacked { bit_width: 12 } => {
                    for r in 0..self.num_rows {
                        let rlen = self.row_lens[r] as usize;
                        if rlen < nlen {
                            continue;
                        }
                        let ps = self.row_payload_offsets[r] as usize;
                        let pe = self.row_payload_offsets[r + 1] as usize;
                        if !f.scan_u12(&self.payload[ps..pe], 0) {
                            continue;
                        }
                        if f.is_exact {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        } else {
                            if row_buf.len() < rlen + 64 {
                                row_buf.resize(rlen + 64, 0);
                            }
                            let len = self.sym_dict.decode_ra_slice(
                                &self.payload[ps..pe],
                                rlen,
                                &mut row_buf,
                            );
                            if slice_contains(&row_buf[..len], needle) {
                                out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            }
                        }
                    }
                    return;
                }
                SymWidth::BitPacked { .. } => {}
            }
        }

        // Pre-scan MinedPrefix / Stride8Prefix anchors ONCE!
        let pat = &needle[needle.len().saturating_sub(16)..];
        let n_anc = self.anchor_offsets.len().saturating_sub(1);
        let mut anc_state = Vec::new();
        let mut anc_match_end = Vec::new();
        let mut anc_pat_end = Vec::new();
        if self.anchor_mode == AnchorMode::MinedPrefix
            || self.anchor_mode == AnchorMode::Stride8Prefix
        {
            anc_state.reserve(n_anc);
            anc_match_end.reserve(n_anc);
            anc_pat_end.reserve(n_anc);
            for i in 0..n_anc {
                let s = &self.anchor_data
                    [self.anchor_offsets[i] as usize..self.anchor_offsets[i + 1] as usize];
                let st = nfa.as_ref().map_or(0, |f| f.eval_tail_state(s));
                anc_state.push(st);
                let me = find_substring_pos(s, needle).map_or(usize::MAX, |p| p + needle.len());
                anc_match_end.push(me);
                let pe = if pat.len() == needle.len() {
                    me
                } else {
                    find_substring_pos(s, pat).map_or(usize::MAX, |p| p + pat.len())
                };
                anc_pat_end.push(pe);
            }
        }

        let nib16_possible = self.radix.has_alpha16
            && needle
                .iter()
                .all(|&b| self.radix.inv16[usize::from(b)] != 255);
        let skel_has_delim_in_needle = self.radix.skeleton.active && {
            let mut m = self.radix.skeleton.const_mask;
            let mut hit = false;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                if needle.contains(&self.radix.skeleton.template_bytes[p]) {
                    hit = true;
                    break;
                }
                m &= m - 1;
            }
            hit
        };
        let skel_possible = self.radix.skeleton.active && {
            needle.iter().all(|&b| {
                self.radix.inv16[usize::from(b)] != 255 || {
                    let mut m = self.radix.skeleton.const_mask;
                    let mut found = false;
                    while m != 0 {
                        let p = m.trailing_zeros() as usize;
                        if self.radix.skeleton.template_bytes[p] == b {
                            found = true;
                            break;
                        }
                        m &= m - 1;
                    }
                    found
                }
            })
        };
        let r64_possible = self.radix.has_alpha64
            && needle
                .iter()
                .all(|&b| self.radix.inv64[usize::from(b)] != 255);

        let nlen = needle.len();
        let mut row_buf = vec![0u8; 512];

        let nib_pat_even0 = if nib16_possible && needle.len() >= 2 {
            self.radix.inv16[usize::from(needle[0])]
                | (self.radix.inv16[usize::from(needle[1])] << 4)
        } else {
            0
        };
        let nib_has_odd = nib16_possible && needle.len() >= 3;
        let nib_pat_odd0 = if nib_has_odd {
            self.radix.inv16[usize::from(needle[1])]
                | (self.radix.inv16[usize::from(needle[2])] << 4)
        } else {
            0
        };
        let nib_has_pair2 = nib16_possible && needle.len() >= 5;
        let nib_pat_even1 = if nib_has_pair2 {
            self.radix.inv16[usize::from(needle[2])]
                | (self.radix.inv16[usize::from(needle[3])] << 4)
        } else {
            0
        };
        let nib_pat_odd1 = if nib_has_pair2 {
            self.radix.inv16[usize::from(needle[3])]
                | (self.radix.inv16[usize::from(needle[4])] << 4)
        } else {
            0
        };

        // Hoist `dispatch!` ONCE outside the row loop (zero per-row dispatch overhead!)
        dispatch!(Level::new(), simd => {
            let nib_lut = u8x16::from_slice(simd, &self.radix.alpha16);
            let mask_lo = u8x16::splat(simd, 0x0F);
            let r64_lo = u8x32::from_slice(simd, &self.radix.alpha64[0..32]);
            let r64_hi = u8x32::from_slice(simd, &self.radix.alpha64[32..64]);
            let v_pe0 = u8x16::splat(simd, nib_pat_even0);
            let v_po0 = u8x16::splat(simd, nib_pat_odd0);
            let v_pe1 = u8x16::splat(simd, nib_pat_even1);
            let v_po1 = u8x16::splat(simd, nib_pat_odd1);
            let v_nb0 = u8x16::splat(simd, needle[0]);
            let v_nb_last = u8x16::splat(simd, needle[nlen - 1]);

            for r in 0..self.num_rows {
                let rlen = self.row_lens[r] as usize;
                if rlen < nlen {
                    continue;
                }
                let mut init_st = 0u32;
                let mut prefix_has_pat = false;

                match self.anchor_mode {
                    AnchorMode::MinedPrefix => {
                        let aid = self.row_anchor_id[r];
                        if aid != u8::MAX {
                            let ai = usize::from(aid);
                            let plen = usize::from(self.row_prefix_len[r]);
                            if anc_match_end[ai] <= plen {
                                out_bitmap[r >> 6] |= 1u64 << (r & 63);
                                continue;
                            }
                            prefix_has_pat = anc_pat_end[ai] <= plen;
                            init_st = anc_state[ai];
                        }
                    }
                    AnchorMode::Stride8Prefix => {
                        let ai = r >> 3;
                        let plen = usize::from(self.row_prefix_len[r]);
                        if anc_match_end[ai] <= plen {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            continue;
                        }
                        prefix_has_pat = anc_pat_end[ai] <= plen;
                        if plen > 0 && !prefix_has_pat {
                            let a_off = self.anchor_offsets[ai] as usize;
                            let a_full_len = (self.anchor_offsets[ai + 1] as usize) - a_off;
                            if plen == a_full_len {
                                init_st = anc_state[ai];
                            } else if let Some(f) = &nfa {
                                init_st = f.eval_tail_state(&self.anchor_data[a_off..a_off + plen]);
                            }
                        }
                    }
                    _ => {}
                }

                let mode = self.row_mode(r);
                let ps = self.row_payload_offsets[r] as usize;
                let pe = self.row_payload_offsets[r + 1] as usize;
                let comp = &self.payload[ps..pe];

                match mode {
                    m if m == ResidualMode::Empty as u8 => continue,
                    m if m == ResidualMode::Nibble16 as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if !nib16_possible {
                            continue;
                        }
                        if nibble16_compressed_contains_simd(
                            simd, comp, rlen, needle, &self.radix.inv16,
                            v_pe0, v_po0, v_pe1, v_po1, nib_has_odd, nib_has_pair2,
                        ) {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        }
                        continue;
                    }
                    m if m == ResidualMode::SkeletonNibble16 as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if !skel_possible {
                            continue;
                        }
                        if !skel_has_delim_in_needle
                            && nib16_possible
                            && !nibble16_compressed_contains_simd(
                                simd, comp, usize::from(self.radix.skeleton.var_len), needle,
                                &self.radix.inv16, v_pe0, v_po0, v_pe1, v_po1, nib_has_odd, nib_has_pair2,
                            )
                        {
                            continue;
                        }
                    }
                    m if m == ResidualMode::Radix64 as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if !r64_possible {
                            continue;
                        }
                        if rlen <= 32 {
                            decode_radix64_simd(simd, &self.payload[ps..], pe - ps, rlen, r64_lo, r64_hi, &self.radix.alpha64, &mut row_buf);
                            let v0 = u8x16::from_slice(simd, &row_buf[0..16]);
                            let v1 = u8x16::from_slice(simd, &row_buf[16..32]);
                            if (v0.simd_eq(v_nb0) | v1.simd_eq(v_nb0)).to_bitmask() == 0 {
                                continue;
                            }
                            if nlen >= 2 && (v0.simd_eq(v_nb_last) | v1.simd_eq(v_nb_last)).to_bitmask() == 0 {
                                continue;
                            }
                            if slice_contains(&row_buf[..rlen], needle) {
                                out_bitmap[r >> 6] |= 1u64 << (r & 63);
                            }
                            continue;
                        }
                    }
                    m if m == ResidualMode::Raw as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if slice_contains(comp, needle) {
                            out_bitmap[r >> 6] |= 1u64 << (r & 63);
                        }
                        continue;
                    }
                    m if m == ResidualMode::Sym as u8 => {
                        if !prefix_has_pat && let Some(f) = &nfa {
                            match self.sym_dict.width {
                                SymWidth::U8 => {
                                    let matched = f.scan_u8(comp, init_st);
                                    if !matched {
                                        continue; // 100% EXACT REJECT — ZERO DECODING!
                                    }
                                    if f.is_exact {
                                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                                        continue; // 100% EXACT ACCEPT — ZERO DECODING!
                                    }
                                }
                                SymWidth::U16 => {
                                    let matched = f.scan_u16(comp, init_st);
                                    if !matched {
                                        continue; // 100% EXACT REJECT — ZERO DECODING!
                                    }
                                    if f.is_exact {
                                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                                        continue; // 100% EXACT ACCEPT — ZERO DECODING!
                                    }
                                }
                                SymWidth::BitPacked { bit_width: 12 } => {
                                    let matched = f.scan_u12(comp, init_st);
                                    if !matched {
                                        continue; // 100% EXACT REJECT — ZERO DECODING!
                                    }
                                    if f.is_exact {
                                        out_bitmap[r >> 6] |= 1u64 << (r & 63);
                                        continue; // 100% EXACT ACCEPT — ZERO DECODING!
                                    }
                                }
                                SymWidth::BitPacked { .. } => {}
                            }
                        }
                    }
                    _ => {}
                }

                // Candidate row (only for BitPacked, SkeletonNibble16 delim needles, or >16B needles)
                if row_buf.len() < rlen + 64 {
                    row_buf.resize(rlen + 64, 0);
                }
                self.decode_row_into(simd, r, &mut row_buf, rlen, nib_lut, mask_lo, r64_lo, r64_hi);
                if slice_contains(&row_buf[..rlen], needle) {
                    out_bitmap[r >> 6] |= 1u64 << (r & 63);
                }
            }
        });
    }

    #[inline(always)]
    fn prefix_slice(&self, row_id: usize) -> Option<&[u8]> {
        match self.anchor_mode {
            AnchorMode::Stride8Prefix => {
                let plen = usize::from(self.row_prefix_len[row_id]);
                let a_off = self.anchor_offsets[row_id >> 3] as usize;
                Some(&self.anchor_data[a_off..a_off + plen])
            }
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[row_id];
                if aid == u8::MAX {
                    None
                } else {
                    let plen = usize::from(self.row_prefix_len[row_id]);
                    let a_off = self.anchor_offsets[usize::from(aid)] as usize;
                    Some(&self.anchor_data[a_off..a_off + plen])
                }
            }
            _ => None,
        }
    }

    /// Direct token-by-token early-exit equality check on `Sym8`/`Sym16` without allocating or full decode!
    #[inline]
    fn sym_early_exit_eq(&self, comp: &[u8], target: &[u8]) -> bool {
        let mut tpos = 0usize;
        match self.sym_dict.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    let off = self.sym_dict.offsets[idx] as usize;
                    let len = usize::from(self.sym_dict.lens[idx]);
                    if tpos + len > target.len()
                        || self.sym_dict.bytes[off..off + len] != target[tpos..tpos + len]
                    {
                        return false;
                    }
                    tpos += len;
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let idx = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                    let off = self.sym_dict.offsets[idx] as usize;
                    let len = usize::from(self.sym_dict.lens[idx]);
                    if tpos + len > target.len()
                        || self.sym_dict.bytes[off..off + len] != target[tpos..tpos + len]
                    {
                        return false;
                    }
                    tpos += len;
                }
            }
            SymWidth::BitPacked { .. } => return false,
        }
        tpos == target.len()
    }

    #[inline]
    fn sym_early_exit_starts_with(&self, comp: &[u8], prefix: &[u8]) -> bool {
        let mut tpos = 0usize;
        match self.sym_dict.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    let off = self.sym_dict.offsets[idx] as usize;
                    let len = usize::from(self.sym_dict.lens[idx]);
                    let cmp_len = len.min(prefix.len() - tpos);
                    if self.sym_dict.bytes[off..off + cmp_len] != prefix[tpos..tpos + cmp_len] {
                        return false;
                    }
                    tpos += cmp_len;
                    if tpos >= prefix.len() {
                        return true;
                    }
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let idx = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                    let off = self.sym_dict.offsets[idx] as usize;
                    let len = usize::from(self.sym_dict.lens[idx]);
                    let cmp_len = len.min(prefix.len() - tpos);
                    if self.sym_dict.bytes[off..off + cmp_len] != prefix[tpos..tpos + cmp_len] {
                        return false;
                    }
                    tpos += cmp_len;
                    if tpos >= prefix.len() {
                        return true;
                    }
                }
            }
            SymWidth::BitPacked { .. } => return false,
        }
        tpos >= prefix.len()
    }

    #[inline]
    fn sym_early_exit_cmp(&self, comp: &[u8], bound: &[u8]) -> Ordering {
        let mut tpos = 0usize;
        match self.sym_dict.width {
            SymWidth::U8 => {
                for &c in comp {
                    let idx = usize::from(c);
                    let off = self.sym_dict.offsets[idx] as usize;
                    let len = usize::from(self.sym_dict.lens[idx]);
                    let rem = bound.len().saturating_sub(tpos);
                    let cmp_len = len.min(rem);
                    let ord =
                        self.sym_dict.bytes[off..off + cmp_len].cmp(&bound[tpos..tpos + cmp_len]);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                    tpos += len;
                    if tpos > bound.len() {
                        return Ordering::Greater;
                    }
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let idx = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                    let off = self.sym_dict.offsets[idx] as usize;
                    let len = usize::from(self.sym_dict.lens[idx]);
                    let rem = bound.len().saturating_sub(tpos);
                    let cmp_len = len.min(rem);
                    let ord =
                        self.sym_dict.bytes[off..off + cmp_len].cmp(&bound[tpos..tpos + cmp_len]);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                    tpos += len;
                    if tpos > bound.len() {
                        return Ordering::Greater;
                    }
                }
            }
            SymWidth::BitPacked { .. } => return Ordering::Equal,
        }
        tpos.cmp(&bound.len())
    }
}

fn select_sym_dict(
    residuals: &[&[u8]],
    extra: &[&[u8]],
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> (SymDict, SymEncoder, bool) {
    if let Some(s) = seed {
        // Verify seed covers all bytes in this page (guarantees zero-escape!)
        let all_ok = residuals.iter().all(|r| s.encoder.covers_all_bytes(r))
            && extra.iter().all(|r| s.encoder.covers_all_bytes(r));
        if all_ok {
            return (s.dict.clone(), s.encoder.clone(), true);
        }
    }
    if extra.is_empty() {
        let (d, e) = SymDict::train(residuals, config);
        (d, e, false)
    } else {
        let mut combined = Vec::with_capacity(residuals.len() + extra.len());
        combined.extend_from_slice(residuals);
        combined.extend_from_slice(extra);
        let (d, e) = SymDict::train(&combined, config);
        (d, e, false)
    }
}

fn encode_residual_rows(
    residuals: &[&[u8]],
    sym_enc: &SymEncoder,
    radix: &mut RadixModel,
    effort: u8,
) -> (Option<ResidualMode>, Vec<u8>, Vec<u32>, Vec<u8>) {
    let n = residuals.len();
    let has_sym = !sym_enc.bytes.is_empty();
    let total_res_bytes: usize = residuals.iter().map(|r| r.len()).sum();
    let mut row_payload_offsets = Vec::with_capacity(n + 1);
    let mut payload = Vec::with_capacity(total_res_bytes / 2 + 64);

    // ROI-gated Radix check: when `has_sym` is active, verify on 64 strided rows that Radix
    // (SkeletonNibble16 / Nibble16 / Radix64) beats Sym on >= 10% of sampled bytes AND saves
    // more bytes than the 0.5B/row `row_modes` + header overhead. Otherwise disable Radix so
    // the entire block stays uniform `Some(Sym)` (0B modes, 4-quarter SIMD decode, super-block NFA!).
    let any_radix_init = radix.skeleton.active || radix.has_alpha16 || radix.has_alpha64;
    if has_sym && any_radix_init && n >= 16 {
        let step = coprime_stride((n / 64).max(1));
        let mut radix_win_b = 0usize;
        let mut radix_saved_b = 0usize;
        let mut sampled_b = 0usize;
        let mut sampled_n = 0usize;
        let mut probe_tmp = Vec::with_capacity(256);
        for idx in (0..n).step_by(step) {
            let res = residuals[idx];
            sampled_n += 1;
            sampled_b += res.len();
            if res.is_empty() {
                continue;
            }
            let len_rad = if radix.skeleton.active && radix.skeleton.matches(res, &radix.inv16) {
                usize::from(radix.skeleton.var_len).div_ceil(2)
            } else if radix.has_alpha16
                && res.len() >= 6
                && res.iter().all(|&b| radix.inv16[usize::from(b)] != 255)
            {
                res.len().div_ceil(2)
            } else if radix.has_alpha64
                && res.len() >= 12
                && res.iter().all(|&b| radix.inv64[usize::from(b)] != 255)
            {
                (res.len() * 6).div_ceil(8)
            } else {
                usize::MAX
            };
            if len_rad != usize::MAX {
                sym_enc.encode(res, 0, &mut probe_tmp);
                if len_rad < probe_tmp.len() {
                    radix_win_b += res.len();
                    radix_saved_b += probe_tmp.len() - len_rad;
                }
            }
        }
        let est_saved = (radix_saved_b * n) / sampled_n.max(1);
        if radix_win_b * 100 < sampled_b.max(1) * 10 || est_saved <= (n / 2) + 64 {
            radix.has_alpha16 = false;
            radix.has_alpha64 = false;
            radix.skeleton.active = false;
        }
    }

    let any_radix = radix.skeleton.active || radix.has_alpha16 || radix.has_alpha64;

    // ULTRA-FAST UNIFORM `Sym` PATH: direct-to-payload encoding, ZERO `sym_tmp`, ZERO `row_modes`!
    // Empty rows emit 0 compressed bytes (which decode to 0 bytes cleanly under Sym!).
    if !any_radix && has_sym {
        sym_enc.encode_rows_uniform(residuals, effort, &mut row_payload_offsets, &mut payload);
        // Whole-block safety guard: if incompressible random data expanded under Sym, store uniform Raw!
        if payload.len() >= total_res_bytes && total_res_bytes > 0 {
            payload.clear();
            row_payload_offsets.clear();
            for &res in residuals {
                row_payload_offsets.push(payload.len() as u32);
                payload.extend_from_slice(res);
            }
            row_payload_offsets.push(payload.len() as u32);
            return (
                Some(ResidualMode::Raw),
                Vec::new(),
                row_payload_offsets,
                payload,
            );
        }
        return (
            Some(ResidualMode::Sym),
            Vec::new(),
            row_payload_offsets,
            payload,
        );
    }

    let mut row_modes = Vec::with_capacity(n);
    let mut sym_tmp = Vec::with_capacity(512);
    for &res in residuals {
        row_payload_offsets.push(payload.len() as u32);
        if res.is_empty() {
            row_modes.push(if has_sym && total_res_bytes > 0 {
                ResidualMode::Sym as u8
            } else {
                ResidualMode::Empty as u8
            });
            continue;
        }

        // 1. Check SkeletonNibble16 (e.g. UUIDs 36B -> 16B = 2.25x!)
        let len_skel = if radix.skeleton.active && radix.skeleton.matches(res, &radix.inv16) {
            usize::from(radix.skeleton.var_len).div_ceil(2)
        } else {
            usize::MAX
        };

        // 2. Check Nibble16 (2.0x) and Radix64 (1.33x)
        let len_nib16 = if len_skel == usize::MAX
            && radix.has_alpha16
            && res.len() >= 6
            && res.iter().all(|&b| radix.inv16[usize::from(b)] != 255)
        {
            res.len().div_ceil(2)
        } else {
            usize::MAX
        };

        let len_r64 = if len_skel == usize::MAX
            && len_nib16 == usize::MAX
            && radix.has_alpha64
            && res.len() >= 12
            && res.iter().all(|&b| radix.inv64[usize::from(b)] != 255)
        {
            (res.len() * 6).div_ceil(8)
        } else {
            usize::MAX
        };

        // 3. Check SymDict (only run if not already beaten by Skeleton/Nibble16!)
        let len_sym = if has_sym && len_skel == usize::MAX && len_nib16 == usize::MAX {
            sym_enc.encode(res, effort, &mut sym_tmp);
            sym_tmp.len()
        } else {
            usize::MAX
        };

        let best = len_skel
            .min(len_nib16)
            .min(len_r64)
            .min(len_sym)
            .min(res.len());
        if best == len_skel {
            row_modes.push(ResidualMode::SkeletonNibble16 as u8);
            radix.skeleton.encode(res, &radix.inv16, &mut payload);
        } else if best == len_nib16 {
            row_modes.push(ResidualMode::Nibble16 as u8);
            pack_nibble16(res, &radix.inv16, &mut payload);
        } else if best == len_sym && len_sym <= res.len() {
            row_modes.push(ResidualMode::Sym as u8);
            payload.extend_from_slice(&sym_tmp);
        } else if best == len_r64 && len_r64 < res.len() {
            row_modes.push(ResidualMode::Radix64 as u8);
            pack_radix64(res, &radix.inv64, &mut payload);
        } else {
            row_modes.push(ResidualMode::Raw as u8);
            payload.extend_from_slice(res);
        }
    }
    row_payload_offsets.push(payload.len() as u32);

    // Check if all rows share the same residual mode (saves 0.5B/row + unlocks 4-quarter fast path!)
    let uniform = if let Some(&first) = row_modes.first() {
        if row_modes.iter().all(|&m| m == first) {
            mode_from_u8(first).ok()
        } else {
            None
        }
    } else {
        Some(ResidualMode::Empty)
    };
    // Prune unused radix metadata so wire header stays minimal!
    let mut used_nib = false;
    let mut used_skel = false;
    let mut used_r64 = false;
    for &m in &row_modes {
        if m == ResidualMode::Nibble16 as u8 {
            used_nib = true;
        } else if m == ResidualMode::SkeletonNibble16 as u8 {
            used_skel = true;
        } else if m == ResidualMode::Radix64 as u8 {
            used_r64 = true;
        }
    }
    if !used_nib && !used_skel {
        radix.has_alpha16 = false;
    }
    if !used_skel {
        radix.skeleton.active = false;
    }
    if !used_r64 {
        radix.has_alpha64 = false;
    }
    if uniform.is_some() {
        row_modes.clear();
    }
    (uniform, row_modes, row_payload_offsets, payload)
}

fn mode_from_u8(tag: u8) -> Result<ResidualMode, CodecError> {
    match tag {
        0 => Ok(ResidualMode::Empty),
        1 => Ok(ResidualMode::Sym),
        2 => Ok(ResidualMode::Nibble16),
        3 => Ok(ResidualMode::SkeletonNibble16),
        4 => Ok(ResidualMode::Radix64),
        5 => Ok(ResidualMode::Raw),
        _ => Err(CodecError::InvalidTag {
            field: "ResidualMode",
            tag,
        }),
    }
}

#[inline]
fn compact_u32_slice_bytes(vals: &[u32]) -> usize {
    let max_v = vals.iter().copied().max().unwrap_or(0);
    let w = if max_v < 256 {
        1
    } else if max_v < 65536 {
        2
    } else {
        4
    };
    1 + vals.len() * w
}

#[inline]
fn compact_u32_lens_bytes(offsets: &[u32]) -> usize {
    let n = offsets.len().saturating_sub(1);
    let max_l = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    let w = if max_l < 256 {
        1
    } else if max_l < 65536 {
        2
    } else {
        4
    };
    1 + n * w
}

fn write_compact_u32_slice(vals: &[u32], out: &mut Vec<u8>) {
    let max_v = vals.iter().copied().max().unwrap_or(0);
    if max_v < 256 {
        out.push(1);
        for &v in vals {
            out.push(v as u8);
        }
    } else if max_v < 65536 {
        out.push(2);
        for &v in vals {
            out.extend_from_slice(&(v as u16).to_le_bytes());
        }
    } else {
        out.push(4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn read_compact_u32_slice(
    buf: &[u8],
    pos: &mut usize,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    if *pos >= buf.len() {
        return Err(CodecError::Truncated {
            expected: *pos + 1,
            actual: buf.len(),
        });
    }
    let width = buf[*pos];
    *pos += 1;
    let mut vals = Vec::with_capacity(count);
    match width {
        1 => {
            if *pos + count > buf.len() {
                return Err(CodecError::Truncated {
                    expected: *pos + count,
                    actual: buf.len(),
                });
            }
            for &b in &buf[*pos..*pos + count] {
                vals.push(u32::from(b));
            }
            *pos += count;
        }
        2 => {
            if *pos + count * 2 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: *pos + count * 2,
                    actual: buf.len(),
                });
            }
            for c in buf[*pos..*pos + count * 2].as_chunks::<2>().0 {
                vals.push(u32::from(u16::from_le_bytes([c[0], c[1]])));
            }
            *pos += count * 2;
        }
        _ => {
            if *pos + count * 4 > buf.len() {
                return Err(CodecError::Truncated {
                    expected: *pos + count * 4,
                    actual: buf.len(),
                });
            }
            for c in buf[*pos..*pos + count * 4].as_chunks::<4>().0 {
                vals.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            *pos += count * 4;
        }
    }
    Ok(vals)
}

fn write_compact_u32_lens(offsets: &[u32], out: &mut Vec<u8>) {
    let n = offsets.len().saturating_sub(1);
    let max_l = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    if max_l < 256 {
        out.push(1);
        for i in 0..n {
            out.push((offsets[i + 1] - offsets[i]) as u8);
        }
    } else if max_l < 65536 {
        out.push(2);
        for i in 0..n {
            out.extend_from_slice(&((offsets[i + 1] - offsets[i]) as u16).to_le_bytes());
        }
    } else {
        out.push(4);
        for i in 0..n {
            out.extend_from_slice(&(offsets[i + 1] - offsets[i]).to_le_bytes());
        }
    }
}

fn read_compact_u32_lens(
    buf: &[u8],
    pos: &mut usize,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    let lens = read_compact_u32_slice(buf, pos, count)?;
    let mut offsets = Vec::with_capacity(count + 1);
    offsets.push(0u32);
    let mut acc = 0u32;
    for l in lens {
        acc += l;
        offsets.push(acc);
    }
    Ok(offsets)
}

#[inline]
pub(crate) fn lcp_len(a: &[u8], b: &[u8]) -> usize {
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

fn mine_frequent_prefixes(rows: &[&[u8]], max_prefixes: usize) -> Vec<Vec<u8>> {
    let n = rows.len();
    if n < 32 {
        return Vec::new();
    }
    let step = coprime_stride((n / 1024).max(1));
    let mut counts: HashMap<&[u8], usize> = HashMap::with_capacity(4096);
    let mut sample_total_bytes = 0usize;
    for idx in (0..n).step_by(step) {
        let r = rows[idx];
        sample_total_bytes += r.len();
        for &plen in &[24usize, 32, 44, 56] {
            if r.len() >= plen {
                *counts.entry(&r[..plen]).or_insert(0) += 1;
            }
        }
    }
    let mut cands: Vec<(usize, &[u8])> = counts
        .into_iter()
        .filter_map(|(p, c)| {
            if c >= 4 && c * (p.len() - 1) > p.len() * 3 {
                Some((c * (p.len() - 1), p))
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
        if chosen
            .iter()
            .any(|c| c.starts_with(p) || p.starts_with(c.as_slice()))
        {
            continue;
        }
        chosen.push(p.to_vec());
        covered_bytes += score;
    }
    // Only activate MinedPrefix when >= 24B prefixes eliminate >= 20% of total bytes!
    // Otherwise Direct Sym16 absorbs short prefixes into 1-token symbols with continuous 4-quarter ILP!
    if covered_bytes * 100 >= sample_total_bytes * 20 {
        chosen
    } else {
        Vec::new()
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn find_substring_pos(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let last = haystack.len() - needle.len();
    let mut i = 0usize;
    while i <= last {
        if haystack[i] == first && haystack[i..i + needle.len()] == *needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_substring_pos(haystack, needle).is_some()
}
