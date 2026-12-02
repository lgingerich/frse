//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE or bit-packed).

use crate::config::CodecError;
use crate::wire::WireReader;

/// Sentinel in `group_const` indicating that a 64-row group is bit-packed in `packed_data`.
pub(crate) const PACKED_GROUP: u32 = u32::MAX;

/// 64-row O(1) mini-block array storing dictionary IDs (constant-run = 1..=4B, or compact bit-packed).
#[derive(Debug, Clone)]
pub(crate) struct MiniBlockIds {
    bit_width: u8,
    /// Per 64-row group: `PACKED_GROUP` (`u32::MAX`) => packed in `packed_data`; otherwise constant ID.
    group_const: Vec<u32>,
    /// Start byte offset in `packed_data` for each packed group.
    group_offsets: Vec<u32>,
    /// Packed bytes padded with +8 trailing zero bytes for branchless 1-load `get()`.
    packed_data: Vec<u8>,
    /// Exact wire length of `packed_data` (excluding the 8-byte in-memory tail pad).
    packed_wire_len: usize,
    /// Precomputed bitmask `(1 << bit_width) - 1` for branchless `get()`.
    id_mask: u64,
}

#[inline]
const fn bit_mask(bit_width: u8) -> u64 {
    match bit_width {
        0 => 0,
        32 => u32::MAX as u64,
        bw => (1u64 << bw) - 1,
    }
}

/// Minimal bit width able to address `distinct` IDs (`0` when there is at most one ID).
#[inline]
const fn id_bit_width(distinct: usize) -> u8 {
    if distinct <= 1 {
        0
    } else {
        (usize::BITS - (distinct - 1).leading_zeros()) as u8
    }
}

impl MiniBlockIds {
    #[must_use]
    pub(crate) fn encode(ids: &[u32], distinct: usize) -> Self {
        let bit_width = id_bit_width(distinct);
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
                group_const.push(PACKED_GROUP);
                group_offsets.push(packed_data.len() as u32);
                if bw == 8 {
                    packed_data.extend(ids[s..e].iter().map(|&v| v as u8));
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
        Self {
            bit_width,
            group_const,
            group_offsets,
            packed_data,
            packed_wire_len,
            id_mask: bit_mask(bit_width),
        }
    }

    #[inline(always)]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline(always)]
    pub(crate) fn group_consts(&self) -> &[u32] {
        &self.group_const
    }

    #[inline(always)]
    pub(crate) fn group_count(&self) -> usize {
        self.group_const.len()
    }

    /// Borrow the raw packed bytes for an 8-bit group `g` of length `count`.
    #[inline(always)]
    pub(crate) fn packed_u8_group(&self, g: usize, count: usize) -> &[u8] {
        let base = self.group_offsets[g] as usize;
        &self.packed_data[base..base + count]
    }

    /// Look up the dictionary ID for `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub(crate) fn get(&self, row_id: usize) -> u32 {
        let g = row_id >> 6;
        let c = self.group_const[g];
        if c != PACKED_GROUP {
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

    /// Unpack a single 64-row packed group into `buf` (zero heap allocation).
    #[inline(always)]
    pub(crate) fn unpack_group(&self, g: usize, count: usize, buf: &mut [u32; 64]) {
        let bw = usize::from(self.bit_width);
        let base = self.group_offsets[g] as usize;
        if bw == 8 {
            for (dst, &src) in buf.iter_mut().zip(&self.packed_data[base..base + count]) {
                *dst = u32::from(src);
            }
            return;
        }
        let mask = self.id_mask;
        if bw <= 12 && count == 64 && base + 8 <= self.packed_data.len() {
            // Unrolled word-loaded bit unpack (4 IDs per u64 load).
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
    pub(crate) fn wire_bytes(&self) -> usize {
        let n_groups = self.group_const.len();
        let bmap_bytes = n_groups.div_ceil(8);
        let id_bytes = usize::from(self.bit_width).div_ceil(8).max(1);
        let const_cnt = self
            .group_const
            .iter()
            .filter(|&&c| c != PACKED_GROUP)
            .count();
        1 + 4 + bmap_bytes + const_cnt * id_bytes + 4 + self.packed_wire_len
    }

    pub(crate) fn write_wire(&self, out: &mut Vec<u8>) {
        out.push(self.bit_width);
        let n_groups = self.group_const.len();
        out.extend_from_slice(&(n_groups as u32).to_le_bytes());
        let bmap_bytes = n_groups.div_ceil(8);
        let bmap_start = out.len();
        out.resize(bmap_start + bmap_bytes, 0);
        let id_bytes = usize::from(self.bit_width).div_ceil(8).max(1);
        for (g, &c) in self.group_const.iter().enumerate() {
            if c != PACKED_GROUP {
                out[bmap_start + (g >> 3)] |= 1u8 << (g & 7);
                let le = c.to_le_bytes();
                out.extend_from_slice(&le[..id_bytes]);
            }
        }
        out.extend_from_slice(&(self.packed_wire_len as u32).to_le_bytes());
        out.extend_from_slice(&self.packed_data[..self.packed_wire_len]);
    }

    /// Deserialize and fully validate a `MiniBlockIds` array from `reader`.
    ///
    /// Every constant and bit-packed dictionary ID is verified to be strictly less than `max_id`.
    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        num_rows: usize,
        max_id: usize,
    ) -> Result<Self, CodecError> {
        let bit_width = reader.read_u8()?;
        // Query fast paths pick their ID representation from `bit_width` (e.g. byte-wide
        // compares when it is 8), so it must be exactly the width the encoder derives.
        if bit_width != id_bit_width(max_id) {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block bit_width does not match the anchor count",
            });
        }
        let n_groups = reader.read_u32_le()? as usize;
        let expected_groups = num_rows.div_ceil(64);
        if n_groups != expected_groups {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block group count does not match num_rows",
            });
        }
        let bmap_bytes = n_groups.div_ceil(8);
        let bmap = reader.read_bytes(bmap_bytes)?;
        let bw = usize::from(bit_width);
        let id_bytes = bw.div_ceil(8).max(1);

        let mut group_const = Vec::with_capacity(n_groups);
        let mut group_offsets = Vec::with_capacity(n_groups);
        let mut packed_off = 0usize;

        for g in 0..n_groups {
            let is_const = ((bmap[g >> 3] >> (g & 7)) & 1) != 0;
            if is_const {
                let raw_id = reader.read_bytes(id_bytes)?;
                let mut le = [0u8; 4];
                le[..id_bytes].copy_from_slice(raw_id);
                let id = u32::from_le_bytes(le);
                if id == PACKED_GROUP || (id as usize) >= max_id {
                    return Err(CodecError::CorruptBlock {
                        detail: "mini-block constant ID out of anchor bounds",
                    });
                }
                group_const.push(id);
                group_offsets.push(0);
            } else {
                if bw == 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "packed mini-block group with zero bit_width",
                    });
                }
                let off_u32 = u32::try_from(packed_off).map_err(|_| CodecError::CorruptBlock {
                    detail: "mini-block packed offset overflow",
                })?;
                group_const.push(PACKED_GROUP);
                group_offsets.push(off_u32);
                let count = (num_rows - g * 64).min(64);
                let bytes = if bw == 8 {
                    count
                } else {
                    (count * bw).div_ceil(8)
                };
                packed_off = packed_off
                    .checked_add(bytes)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    })?;
            }
        }

        let plen = reader.read_u32_le()? as usize;
        if plen != packed_off {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed payload length mismatch",
            });
        }
        let raw_packed = reader.read_bytes(plen)?;
        let mut packed_data = Vec::with_capacity(plen + 8);
        packed_data.extend_from_slice(raw_packed);
        packed_data.resize(plen + 8, 0);

        let mini = Self {
            bit_width,
            group_const,
            group_offsets,
            packed_data,
            packed_wire_len: plen,
            id_mask: bit_mask(bit_width),
        };

        // Validate every packed ID against `max_id` so subsequent O(1) lookups can never OOB.
        let mut grp_buf = [0u32; 64];
        for g in 0..n_groups {
            if mini.group_const[g] == PACKED_GROUP {
                let count = (num_rows - g * 64).min(64);
                mini.unpack_group(g, count, &mut grp_buf);
                for &id in grp_buf.iter().take(count) {
                    if (id as usize) >= max_id {
                        return Err(CodecError::CorruptBlock {
                            detail: "mini-block packed ID out of anchor bounds",
                        });
                    }
                }
            }
        }

        Ok(mini)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_various_bit_widths_and_lengths() {
        for distinct in [1usize, 2, 16, 256, 300, 4096, 70_000] {
            for len in [0usize, 1, 63, 64, 65, 130, 200] {
                let mut ids = Vec::with_capacity(len);
                for i in 0..len {
                    // Mix constant groups and packed groups.
                    let v = if (i / 64) % 2 == 0 {
                        (i % distinct) as u32
                    } else {
                        (distinct - 1) as u32
                    };
                    ids.push(v);
                }
                let mini = MiniBlockIds::encode(&ids, distinct);
                let mut wire = Vec::new();
                mini.write_wire(&mut wire);
                assert_eq!(wire.len(), mini.wire_bytes());

                let mut reader = WireReader::new(&wire);
                let Ok(decoded) = MiniBlockIds::read_wire(&mut reader, len, distinct) else {
                    panic!("MiniBlockIds::read_wire should succeed");
                };
                assert!(reader.finish().is_ok());
                assert_eq!(decoded.group_count(), len.div_ceil(64));
                for (i, &expected) in ids.iter().enumerate() {
                    assert_eq!(decoded.get(i), expected, "mismatch at row {i}");
                }
            }
        }
    }

    #[test]
    fn rejects_non_canonical_bit_width_and_oob_ids() {
        let bad_width = |detail| Err(CodecError::CorruptBlock { detail });

        // bit_width = 33 must be rejected without panicking.
        let mut r = WireReader::new(&[33, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 1, 10).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        // 8-bit IDs declared for 300 anchors would alias IDs >= 256 in byte-wide fast paths.
        let ids: Vec<u32> = (0..64).map(|i| i % 10).collect();
        let mut wire = Vec::new();
        MiniBlockIds::encode(&ids, 200).write_wire(&mut wire);
        assert_eq!(wire[0], 8);
        let mut r = WireReader::new(&wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 64, 300).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        // Constant ID >= max_id must be rejected.
        let mut wire = Vec::new();
        MiniBlockIds::encode(&[5u32; 64], 5).write_wire(&mut wire);
        let mut r = WireReader::new(&wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 64, 5).map(|_| ()),
            bad_width("mini-block constant ID out of anchor bounds")
        );
    }
}
