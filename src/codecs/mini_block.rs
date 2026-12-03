//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE or bit-packed).

use crate::errors::CodecError;
use crate::util::shrink_if_oversized;
use crate::util::wire::{WireReader, WireSink};

/// Internal sentinel indicating a 64-row group is bit-packed in `packed_data`.
const PACKED_GROUP: u32 = u32::MAX;

/// Representation of a single 64-row group inside [`MiniBlockIds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupKind {
    /// All rows in the group share a single dictionary ID.
    Constant(u32),
    /// Row IDs are bit-packed in `packed_data`.
    Packed,
}

/// 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE or bit-packed).
#[derive(Debug, Clone)]
pub(crate) struct MiniBlockIds {
    bit_width: u8,
    group_const: Vec<u32>,
    /// Byte offsets into `packed_data` per group (empty when all groups are constant).
    group_offsets: Vec<u32>,
    /// Packed bytes padded with +8 trailing zero bytes for branchless 1-load `get()`.
    packed_data: Vec<u8>,
    packed_wire_len: usize,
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

#[inline]
const fn packed_group_bytes(count: usize, bw: usize) -> usize {
    if bw == 8 {
        count
    } else {
        (count * bw).div_ceil(8)
    }
}

struct ParsedMiniBlockHeader<'a> {
    bit_width: u8,
    n_groups: usize,
    id_bytes: usize,
    bmap: &'a [u8],
    n_const: usize,
    expected_packed: usize,
}

/// Pre-validate the mini-block header and bitmap, and verify the wire buffer contains all required
/// constant IDs and packed payload bytes **before** allocating any per-group vectors.
fn parse_and_precheck_header<'a>(
    reader: &mut WireReader<'a>,
    num_rows: usize,
    max_id: usize,
) -> Result<ParsedMiniBlockHeader<'a>, CodecError> {
    let bit_width = reader.read_u8()?;
    if bit_width != id_bit_width(max_id) {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block bit_width does not match the anchor count",
        });
    }
    let n_groups = reader.read_u32_le()? as usize;
    if n_groups != num_rows.div_ceil(64) {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block group count does not match num_rows",
        });
    }
    let bmap = reader.read_bytes(n_groups.div_ceil(8))?;
    // Reject non-zero trailing padding bits in the bitmap for canonical wire safety.
    let tail_bits = n_groups & 7;
    if tail_bits != 0 && bmap.last().is_some_and(|&b| b >> tail_bits != 0) {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block bitmap has non-zero padding bits",
        });
    }
    let bw = usize::from(bit_width);
    let id_bytes = bw.div_ceil(8).max(1);

    let n_const: usize = bmap.iter().map(|b| b.count_ones() as usize).sum();
    let n_packed = n_groups - n_const;
    if bw == 0 && n_packed > 0 {
        return Err(CodecError::CorruptBlock {
            detail: "packed mini-block group with zero bit_width",
        });
    }

    let expected_packed = if n_packed == 0 {
        0usize
    } else {
        let last_g = n_groups - 1;
        let last_is_const = ((bmap[last_g >> 3] >> (last_g & 7)) & 1) != 0;
        let full_packed = if last_is_const {
            n_packed
        } else {
            n_packed - 1
        };
        let last_bytes = if last_is_const {
            0
        } else {
            let last_count = num_rows - last_g * 64;
            packed_group_bytes(last_count, bw)
        };
        full_packed
            .checked_mul(packed_group_bytes(64, bw))
            .and_then(|n| n.checked_add(last_bytes))
            .ok_or(CodecError::CorruptBlock {
                detail: "mini-block packed size overflow",
            })?
    };

    let required_wire = n_const
        .checked_mul(id_bytes)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| n.checked_add(expected_packed))
        .ok_or(CodecError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    reader.ensure_remaining(required_wire)?;

    Ok(ParsedMiniBlockHeader {
        bit_width,
        n_groups,
        id_bytes,
        bmap,
        n_const,
        expected_packed,
    })
}

impl MiniBlockIds {
    /// Encode dictionary IDs into 64-row mini-blocks.
    ///
    /// Returns `None` if the bit-packed payload would exceed the `u32::MAX` wire length limit.
    #[must_use]
    pub(crate) fn encode(ids: &[u32], distinct: usize) -> Option<Self> {
        let bit_width = id_bit_width(distinct);
        let bw = usize::from(bit_width);
        let n_groups = ids.len().div_ceil(64);
        let mut group_const = Vec::with_capacity(n_groups);
        let mut group_offsets: Vec<u32> = Vec::new();
        let mut packed_data = Vec::new();

        for g in 0..n_groups {
            let s = g * 64;
            let e = (s + 64).min(ids.len());
            let first = ids[s];
            if bw == 0 || ids[s..e].iter().all(|&v| v == first) {
                group_const.push(first);
                if !group_offsets.is_empty() {
                    group_offsets.push(0);
                }
            } else {
                if group_offsets.is_empty() {
                    group_offsets.reserve_exact(n_groups);
                    group_offsets.resize(g, 0);
                }
                let group_off = u32::try_from(packed_data.len()).ok()?;
                group_const.push(PACKED_GROUP);
                group_offsets.push(group_off);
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
        if u32::try_from(packed_wire_len).is_err() {
            return None;
        }
        if packed_wire_len > 0 {
            packed_data.resize(packed_wire_len + 8, 0);
            shrink_if_oversized(&mut packed_data);
        }
        Some(Self {
            bit_width,
            group_const,
            group_offsets,
            packed_data,
            packed_wire_len,
            id_mask: bit_mask(bit_width),
        })
    }

    #[inline(always)]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline(always)]
    pub(crate) fn group_count(&self) -> usize {
        self.group_const.len()
    }

    #[inline(always)]
    pub(crate) fn group_kind(&self, g: usize) -> GroupKind {
        let c = self.group_const[g];
        if c == PACKED_GROUP {
            GroupKind::Packed
        } else {
            GroupKind::Constant(c)
        }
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

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.push_byte(self.bit_width);
        let n_groups = self.group_const.len();
        out.write_u32_le(n_groups as u32);
        let bmap_bytes = n_groups.div_ceil(8);
        let id_bytes = usize::from(self.bit_width).div_ceil(8).max(1);
        for byte_idx in 0..bmap_bytes {
            let mut b = 0u8;
            let base = byte_idx * 8;
            for bit in 0..8 {
                if base + bit < n_groups && self.group_const[base + bit] != PACKED_GROUP {
                    b |= 1u8 << bit;
                }
            }
            out.push_byte(b);
        }
        for &c in &self.group_const {
            if c != PACKED_GROUP {
                out.extend_bytes(&c.to_le_bytes()[..id_bytes]);
            }
        }
        out.write_u32_le(self.packed_wire_len as u32);
        out.extend_bytes(&self.packed_data[..self.packed_wire_len]);
    }

    /// Deserialize and fully validate a `MiniBlockIds` array from `reader`.
    ///
    /// Every constant and bit-packed dictionary ID is verified to be strictly less than `max_id`.
    /// Wire length is verified before allocating per-group metadata so malformed inputs cannot
    /// trigger oversized reservations.
    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        num_rows: usize,
        max_id: usize,
    ) -> Result<Self, CodecError> {
        let ParsedMiniBlockHeader {
            bit_width,
            n_groups,
            id_bytes,
            bmap,
            n_const,
            expected_packed,
        } = parse_and_precheck_header(reader, num_rows, max_id)?;
        let bw = usize::from(bit_width);
        let has_packed = n_const < n_groups;

        let mut group_const = Vec::with_capacity(n_groups);
        let mut group_offsets = if has_packed {
            Vec::with_capacity(n_groups)
        } else {
            Vec::new()
        };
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
                if has_packed {
                    group_offsets.push(0);
                }
            } else {
                let off_u32 = u32::try_from(packed_off).map_err(|_| CodecError::CorruptBlock {
                    detail: "mini-block packed offset overflow",
                })?;
                group_const.push(PACKED_GROUP);
                group_offsets.push(off_u32);
                let count = (num_rows - g * 64).min(64);
                let bytes = packed_group_bytes(count, bw);
                packed_off = packed_off
                    .checked_add(bytes)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    })?;
            }
        }
        debug_assert_eq!(packed_off, expected_packed);

        let plen = reader.read_u32_le()? as usize;
        if plen != packed_off {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed payload length mismatch",
            });
        }
        let raw_packed = reader.read_bytes(plen)?;

        let full_power_of_two = bw > 0 && (1u64 << bw) == (max_id as u64);
        validate_raw_packed_groups(
            raw_packed,
            &group_const,
            &group_offsets,
            num_rows,
            bw,
            max_id,
            full_power_of_two,
        )?;

        let packed_data = if plen > 0 {
            let padded_len = plen.checked_add(8).ok_or(CodecError::CorruptBlock {
                detail: "mini-block padded payload overflow",
            })?;
            let mut buf = Vec::with_capacity(padded_len);
            buf.extend_from_slice(raw_packed);
            buf.resize(padded_len, 0);
            buf
        } else {
            Vec::new()
        };

        let mini = Self {
            bit_width,
            group_const,
            group_offsets,
            packed_data,
            packed_wire_len: plen,
            id_mask: bit_mask(bit_width),
        };
        if !full_power_of_two && bw != 8 {
            mini.validate_packed_oob_ids(num_rows, max_id)?;
        }
        Ok(mini)
    }

    /// Sum uncompressed row lengths directly from borrowed `MiniBlockIds` wire bytes with **zero
    /// heap allocation** (used by [`FrseBlockRef::total_raw_bytes`](crate::FrseBlockRef::total_raw_bytes)).
    pub(crate) fn sum_wire_lengths(
        reader: &mut WireReader<'_>,
        num_rows: usize,
        max_id: usize,
        anchor_len: impl Fn(usize) -> u32,
    ) -> Result<usize, CodecError> {
        let ParsedMiniBlockHeader {
            bit_width,
            n_groups,
            id_bytes,
            bmap,
            n_const,
            expected_packed,
        } = parse_and_precheck_header(reader, num_rows, max_id)?;
        let bw = usize::from(bit_width);
        let mask = bit_mask(bit_width);
        let const_raw = reader.read_bytes(n_const * id_bytes)?;
        let plen = reader.read_u32_le()? as usize;
        if plen != expected_packed {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed payload length mismatch",
            });
        }
        let raw_packed = reader.read_bytes(plen)?;

        let mut total_acc = 0u32;
        let mut const_pos = 0usize;
        let mut packed_pos = 0usize;
        for g in 0..n_groups {
            let count = (num_rows - g * 64).min(64);
            let is_const = ((bmap[g >> 3] >> (g & 7)) & 1) != 0;
            if is_const {
                let mut le = [0u8; 4];
                le[..id_bytes].copy_from_slice(&const_raw[const_pos..const_pos + id_bytes]);
                const_pos += id_bytes;
                let id = u32::from_le_bytes(le);
                if id == PACKED_GROUP || (id as usize) >= max_id {
                    return Err(CodecError::CorruptBlock {
                        detail: "mini-block constant ID out of anchor bounds",
                    });
                }
                let grp_bytes = anchor_len(id as usize).checked_mul(count as u32).ok_or(
                    CodecError::CorruptBlock {
                        detail: "WholeDict total uncompressed length overflow",
                    },
                )?;
                total_acc = total_acc
                    .checked_add(grp_bytes)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "WholeDict total uncompressed length overflow",
                    })?;
            } else {
                let gbytes = packed_group_bytes(count, bw);
                let gslice = &raw_packed[packed_pos..packed_pos + gbytes];
                packed_pos += gbytes;
                if bw == 8 {
                    for &b in gslice {
                        let id = usize::from(b);
                        if id >= max_id {
                            return Err(CodecError::CorruptBlock {
                                detail: "mini-block packed ID out of anchor bounds",
                            });
                        }
                        total_acc = total_acc.checked_add(anchor_len(id)).ok_or(
                            CodecError::CorruptBlock {
                                detail: "WholeDict total uncompressed length overflow",
                            },
                        )?;
                    }
                } else {
                    let mut bi = 0usize;
                    let mut bit_buf = 0u64;
                    let mut bits = 0usize;
                    for _ in 0..count {
                        while bits < bw && bi < gslice.len() {
                            bit_buf |= u64::from(gslice[bi]) << bits;
                            bits += 8;
                            bi += 1;
                        }
                        let id = (bit_buf & mask) as usize;
                        bit_buf >>= bw;
                        bits -= bw;
                        if id >= max_id {
                            return Err(CodecError::CorruptBlock {
                                detail: "mini-block packed ID out of anchor bounds",
                            });
                        }
                        total_acc = total_acc.checked_add(anchor_len(id)).ok_or(
                            CodecError::CorruptBlock {
                                detail: "WholeDict total uncompressed length overflow",
                            },
                        )?;
                    }
                }
            }
        }
        Ok(total_acc as usize)
    }

    fn validate_packed_oob_ids(&self, num_rows: usize, max_id: usize) -> Result<(), CodecError> {
        let mut grp_buf = [0u32; 64];
        for g in 0..self.group_const.len() {
            if self.group_const[g] == PACKED_GROUP {
                let count = (num_rows - g * 64).min(64);
                self.unpack_group(g, count, &mut grp_buf);
                for &id in grp_buf.iter().take(count) {
                    if (id as usize) >= max_id {
                        return Err(CodecError::CorruptBlock {
                            detail: "mini-block packed ID out of anchor bounds",
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Reject non-zero trailing padding bits on partial packed groups and out-of-bounds 8-bit IDs
/// before allocating the padded payload buffer.
fn validate_raw_packed_groups(
    raw_packed: &[u8],
    group_const: &[u32],
    group_offsets: &[u32],
    num_rows: usize,
    bw: usize,
    max_id: usize,
    full_power_of_two: bool,
) -> Result<(), CodecError> {
    if bw == 8 {
        if !full_power_of_two && raw_packed.iter().any(|&b| usize::from(b) >= max_id) {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed ID out of anchor bounds",
            });
        }
        return Ok(());
    }
    for (g, &c) in group_const.iter().enumerate() {
        if c == PACKED_GROUP {
            let count = (num_rows - g * 64).min(64);
            let total_bits = count * bw;
            let rem = total_bits & 7;
            if rem != 0 {
                let off = group_offsets[g] as usize;
                let bytes = total_bits.div_ceil(8);
                if (raw_packed[off + bytes - 1] >> rem) != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "mini-block packed group has non-zero padding bits",
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::wire::CountingSink;

    #[test]
    fn roundtrip_various_bit_widths_and_lengths() {
        for distinct in [1usize, 2, 16, 256, 300, 4096, 70_000] {
            for len in [0usize, 1, 63, 64, 65, 130, 200] {
                let mut ids = Vec::with_capacity(len);
                for i in 0..len {
                    let v = if (i / 64) % 2 == 0 {
                        (i % distinct) as u32
                    } else {
                        (distinct - 1) as u32
                    };
                    ids.push(v);
                }
                let mini = MiniBlockIds::encode(&ids, distinct).unwrap();
                let mut wire = Vec::new();
                mini.write_wire(&mut wire);
                let mut counter = CountingSink::default();
                mini.write_wire(&mut counter);
                assert_eq!(wire.len(), counter.0);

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

        let mut r = WireReader::new(&[33, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 1, 10).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        let ids: Vec<u32> = (0..64).map(|i| i % 10).collect();
        let mut wire = Vec::new();
        MiniBlockIds::encode(&ids, 200)
            .unwrap()
            .write_wire(&mut wire);
        assert_eq!(wire[0], 8);
        let mut r = WireReader::new(&wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 64, 300).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        // Corrupt a packed 8-bit ID to exceed max_id (200).
        let mut bad_u8_wire = wire.clone();
        *bad_u8_wire.last_mut().unwrap() = 200;
        let mut r = WireReader::new(&bad_u8_wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 64, 200).map(|_| ()),
            bad_width("mini-block packed ID out of anchor bounds")
        );

        let mut wire = Vec::new();
        MiniBlockIds::encode(&[5u32; 64], 5)
            .unwrap()
            .write_wire(&mut wire);
        let mut r = WireReader::new(&wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut r, 64, 5).map(|_| ()),
            bad_width("mini-block constant ID out of anchor bounds")
        );
    }

    #[test]
    fn rejects_truncated_before_reserving_large_group_vecs() {
        // 65,536 groups with 1-bit bitmap (8 KiB), but missing the constant IDs (64 KiB+ needed).
        let n_groups = 65_536usize;
        let num_rows = n_groups * 64;
        let mut wire = Vec::with_capacity(5 + n_groups / 8);
        wire.push(0u8); // bit_width = 0 (max_id = 1)
        wire.extend_from_slice(&(n_groups as u32).to_le_bytes());
        wire.resize(5 + n_groups / 8, 0xFF); // all constant groups, zero bytes left
        let mut r = WireReader::new(&wire);
        assert!(matches!(
            MiniBlockIds::read_wire(&mut r, num_rows, 1),
            Err(CodecError::Truncated { .. })
        ));
    }
}
