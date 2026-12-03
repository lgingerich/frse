//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE or bit-packed).

use crate::errors::CodecError;
use crate::util::bitmap::BITMAP_WORD_BITS;
use crate::util::shrink_if_oversized;
use crate::util::wire::{WireReader, WireSink};

/// Number of rows per [`MiniBlockIds`] group (`2^MINI_BLOCK_ROW_SHIFT == 64`).
///
/// Matches [`BITMAP_WORD_BITS`] (`64`) so whole-dictionary filters, hashes, and zone maps
/// process one mini-block group per `u64` bitmap word.
pub(crate) const MINI_BLOCK_ROWS: usize = 64;
/// Base-2 logarithm of [`MINI_BLOCK_ROWS`] (`row_id >> MINI_BLOCK_ROW_SHIFT` gives `group_idx`).
pub(crate) const MINI_BLOCK_ROW_SHIFT: usize = 6;
/// Bitmask for a row's lane inside its [`MINI_BLOCK_ROWS`]-row group (`MINI_BLOCK_ROWS - 1`).
pub(crate) const MINI_BLOCK_ROW_MASK: usize = MINI_BLOCK_ROWS - 1;

const _: () = assert!(MINI_BLOCK_ROWS == (1usize << MINI_BLOCK_ROW_SHIFT));
const _: () = assert!(MINI_BLOCK_ROW_MASK == MINI_BLOCK_ROWS - 1);
const _: () = assert!(MINI_BLOCK_ROWS == BITMAP_WORD_BITS);
const _: () = assert!(MINI_BLOCK_ROWS.is_multiple_of(4));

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
        width => (1u64 << width) - 1,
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
const fn packed_group_bytes(count: usize, bit_width: usize) -> usize {
    if bit_width == 8 {
        count
    } else {
        (count * bit_width).div_ceil(8)
    }
}

struct ParsedMiniBlockHeader<'a> {
    bit_width: u8,
    group_count: usize,
    id_bytes: usize,
    const_bitmap: &'a [u8],
    const_group_count: usize,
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
    let group_count = reader.read_u32_le()? as usize;
    if group_count != num_rows.div_ceil(MINI_BLOCK_ROWS) {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block group count does not match num_rows",
        });
    }
    let const_bitmap = reader.read_bytes(group_count.div_ceil(8))?;
    // Reject non-zero trailing padding bits in the bitmap for canonical wire safety.
    let tail_bits = group_count & 7;
    if tail_bits != 0
        && const_bitmap
            .last()
            .is_some_and(|&byte| byte >> tail_bits != 0)
    {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block bitmap has non-zero padding bits",
        });
    }
    let width = usize::from(bit_width);
    let id_bytes = width.div_ceil(8).max(1);

    let const_group_count: usize = const_bitmap
        .iter()
        .map(|byte| byte.count_ones() as usize)
        .sum();
    let packed_group_count = group_count - const_group_count;
    if width == 0 && packed_group_count > 0 {
        return Err(CodecError::CorruptBlock {
            detail: "packed mini-block group with zero bit_width",
        });
    }

    let expected_packed = if packed_group_count == 0 {
        0usize
    } else {
        let last_group = group_count - 1;
        let last_is_const = ((const_bitmap[last_group >> 3] >> (last_group & 7)) & 1) != 0;
        let full_packed = if last_is_const {
            packed_group_count
        } else {
            packed_group_count - 1
        };
        let last_bytes = if last_is_const {
            0
        } else {
            let last_count = num_rows - last_group * MINI_BLOCK_ROWS;
            packed_group_bytes(last_count, width)
        };
        full_packed
            .checked_mul(packed_group_bytes(MINI_BLOCK_ROWS, width))
            .and_then(|bytes| bytes.checked_add(last_bytes))
            .ok_or(CodecError::CorruptBlock {
                detail: "mini-block packed size overflow",
            })?
    };

    let required_wire = const_group_count
        .checked_mul(id_bytes)
        .and_then(|bytes| bytes.checked_add(4))
        .and_then(|bytes| bytes.checked_add(expected_packed))
        .ok_or(CodecError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    reader.ensure_remaining(required_wire)?;

    Ok(ParsedMiniBlockHeader {
        bit_width,
        group_count,
        id_bytes,
        const_bitmap,
        const_group_count,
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
        let width = usize::from(bit_width);
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);
        let mut group_const = Vec::with_capacity(group_count);
        let mut group_offsets: Vec<u32> = Vec::new();
        let mut packed_data = Vec::new();

        for group_idx in 0..group_count {
            let start = group_idx * MINI_BLOCK_ROWS;
            let end = (start + MINI_BLOCK_ROWS).min(ids.len());
            let first = ids[start];
            if width == 0 || ids[start..end].iter().all(|&id| id == first) {
                group_const.push(first);
                if !group_offsets.is_empty() {
                    group_offsets.push(0);
                }
            } else {
                if group_offsets.is_empty() {
                    group_offsets.reserve_exact(group_count);
                    group_offsets.resize(group_idx, 0);
                }
                let group_offset = u32::try_from(packed_data.len()).ok()?;
                group_const.push(PACKED_GROUP);
                group_offsets.push(group_offset);
                if width == 8 {
                    packed_data.extend(ids[start..end].iter().map(|&id| id as u8));
                } else {
                    let mut bit_buf = 0u64;
                    let mut bits = 0usize;
                    for &id in &ids[start..end] {
                        bit_buf |= u64::from(id) << bits;
                        bits += width;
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
    pub(crate) fn group_kind(&self, group_idx: usize) -> GroupKind {
        let const_id = self.group_const[group_idx];
        if const_id == PACKED_GROUP {
            GroupKind::Packed
        } else {
            GroupKind::Constant(const_id)
        }
    }

    /// Borrow the raw packed bytes for an 8-bit group `group_idx` of length `count`.
    #[inline(always)]
    pub(crate) fn packed_u8_group(&self, group_idx: usize, count: usize) -> &[u8] {
        let base = self.group_offsets[group_idx] as usize;
        &self.packed_data[base..base + count]
    }

    /// Look up the dictionary ID for `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub(crate) fn get(&self, row_id: usize) -> u32 {
        let group_idx = row_id >> MINI_BLOCK_ROW_SHIFT;
        let const_id = self.group_const[group_idx];
        if const_id != PACKED_GROUP {
            return const_id;
        }
        let width = usize::from(self.bit_width);
        let lane = row_id & MINI_BLOCK_ROW_MASK;
        if width == 8 {
            return u32::from(self.packed_data[self.group_offsets[group_idx] as usize + lane]);
        }
        let bit_offset = lane * width;
        let base = self.group_offsets[group_idx] as usize + (bit_offset >> 3);
        let shift = bit_offset & 7;
        let packed = &self.packed_data;
        let word = u64::from_le_bytes([
            packed[base],
            packed[base + 1],
            packed[base + 2],
            packed[base + 3],
            packed[base + 4],
            packed[base + 5],
            packed[base + 6],
            packed[base + 7],
        ]);
        ((word >> shift) & self.id_mask) as u32
    }

    /// Unpack a single 64-row packed group into `buf` (zero heap allocation).
    #[inline(always)]
    pub(crate) fn unpack_group(
        &self,
        group_idx: usize,
        count: usize,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let width = usize::from(self.bit_width);
        let base = self.group_offsets[group_idx] as usize;
        if width == 8 {
            for (dst, &src) in buf.iter_mut().zip(&self.packed_data[base..base + count]) {
                *dst = u32::from(src);
            }
            return;
        }
        let mask = self.id_mask;
        if width <= 12 && count == MINI_BLOCK_ROWS && base + 8 <= self.packed_data.len() {
            let data = &self.packed_data[base..];
            let mut bit_pos = 0usize;
            for lane in (0..MINI_BLOCK_ROWS).step_by(4) {
                let byte_offset = bit_pos >> 3;
                let shift = bit_pos & 7;
                let word = if byte_offset + 8 <= data.len() {
                    u64::from_le_bytes([
                        data[byte_offset],
                        data[byte_offset + 1],
                        data[byte_offset + 2],
                        data[byte_offset + 3],
                        data[byte_offset + 4],
                        data[byte_offset + 5],
                        data[byte_offset + 6],
                        data[byte_offset + 7],
                    ]) >> shift
                } else {
                    let mut tail_word = 0u64;
                    for byte_idx in 0..(data.len() - byte_offset).min(8) {
                        tail_word |= u64::from(data[byte_offset + byte_idx]) << (byte_idx * 8);
                    }
                    tail_word >> shift
                };
                buf[lane] = (word & mask) as u32;
                buf[lane + 1] = ((word >> width) & mask) as u32;
                buf[lane + 2] = ((word >> (width * 2)) & mask) as u32;
                buf[lane + 3] = ((word >> (width * 3)) & mask) as u32;
                bit_pos += width * 4;
            }
            return;
        }
        let mut byte_idx = base;
        let mut bit_buf = 0u64;
        let mut bits = 0usize;
        for slot in buf.iter_mut().take(count) {
            while bits < width && byte_idx < self.packed_data.len() {
                bit_buf |= u64::from(self.packed_data[byte_idx]) << bits;
                bits += 8;
                byte_idx += 1;
            }
            *slot = (bit_buf & mask) as u32;
            bit_buf >>= width;
            bits -= width;
        }
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.push_byte(self.bit_width);
        let group_count = self.group_const.len();
        out.write_u32_le(group_count as u32);
        let bitmap_bytes = group_count.div_ceil(8);
        let id_bytes = usize::from(self.bit_width).div_ceil(8).max(1);
        for byte_idx in 0..bitmap_bytes {
            let mut byte = 0u8;
            let base = byte_idx * 8;
            for bit in 0..8 {
                if base + bit < group_count && self.group_const[base + bit] != PACKED_GROUP {
                    byte |= 1u8 << bit;
                }
            }
            out.push_byte(byte);
        }
        for &const_id in &self.group_const {
            if const_id != PACKED_GROUP {
                out.extend_bytes(&const_id.to_le_bytes()[..id_bytes]);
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
            group_count,
            id_bytes,
            const_bitmap,
            const_group_count,
            expected_packed,
        } = parse_and_precheck_header(reader, num_rows, max_id)?;
        let width = usize::from(bit_width);
        let has_packed = const_group_count < group_count;

        let mut group_const = Vec::with_capacity(group_count);
        let mut group_offsets = if has_packed {
            Vec::with_capacity(group_count)
        } else {
            Vec::new()
        };
        let mut packed_offset = 0usize;

        for group_idx in 0..group_count {
            let is_const = ((const_bitmap[group_idx >> 3] >> (group_idx & 7)) & 1) != 0;
            if is_const {
                let raw_id = reader.read_bytes(id_bytes)?;
                let mut id_le = [0u8; 4];
                id_le[..id_bytes].copy_from_slice(raw_id);
                let id = u32::from_le_bytes(id_le);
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
                let offset_u32 =
                    u32::try_from(packed_offset).map_err(|_| CodecError::CorruptBlock {
                        detail: "mini-block packed offset overflow",
                    })?;
                group_const.push(PACKED_GROUP);
                group_offsets.push(offset_u32);
                let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                let bytes = packed_group_bytes(count, width);
                packed_offset =
                    packed_offset
                        .checked_add(bytes)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "mini-block packed size overflow",
                        })?;
            }
        }
        debug_assert_eq!(packed_offset, expected_packed);

        let packed_len = reader.read_u32_le()? as usize;
        if packed_len != packed_offset {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed payload length mismatch",
            });
        }
        let raw_packed = reader.read_bytes(packed_len)?;

        let full_power_of_two = width > 0 && (1u64 << width) == (max_id as u64);
        validate_raw_packed_groups(
            raw_packed,
            &group_const,
            &group_offsets,
            num_rows,
            width,
            max_id,
            full_power_of_two,
        )?;

        let packed_data = if packed_len > 0 {
            let padded_len = packed_len.checked_add(8).ok_or(CodecError::CorruptBlock {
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
            packed_wire_len: packed_len,
            id_mask: bit_mask(bit_width),
        };
        if !full_power_of_two && width != 8 {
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
            group_count,
            id_bytes,
            const_bitmap,
            const_group_count,
            expected_packed,
        } = parse_and_precheck_header(reader, num_rows, max_id)?;
        let width = usize::from(bit_width);
        let mask = bit_mask(bit_width);
        let const_raw = reader.read_bytes(const_group_count * id_bytes)?;
        let packed_len = reader.read_u32_le()? as usize;
        if packed_len != expected_packed {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed payload length mismatch",
            });
        }
        let raw_packed = reader.read_bytes(packed_len)?;

        let mut total_bytes = 0u32;
        let mut const_pos = 0usize;
        let mut packed_pos = 0usize;
        for group_idx in 0..group_count {
            let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
            let is_const = ((const_bitmap[group_idx >> 3] >> (group_idx & 7)) & 1) != 0;
            if is_const {
                let mut id_le = [0u8; 4];
                id_le[..id_bytes].copy_from_slice(&const_raw[const_pos..const_pos + id_bytes]);
                const_pos += id_bytes;
                let id = u32::from_le_bytes(id_le);
                if id == PACKED_GROUP || (id as usize) >= max_id {
                    return Err(CodecError::CorruptBlock {
                        detail: "mini-block constant ID out of anchor bounds",
                    });
                }
                let group_bytes = anchor_len(id as usize).checked_mul(count as u32).ok_or(
                    CodecError::CorruptBlock {
                        detail: "WholeDictionary total uncompressed length overflow",
                    },
                )?;
                total_bytes =
                    total_bytes
                        .checked_add(group_bytes)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "WholeDictionary total uncompressed length overflow",
                        })?;
            } else {
                let group_bytes = packed_group_bytes(count, width);
                let group_slice = &raw_packed[packed_pos..packed_pos + group_bytes];
                packed_pos += group_bytes;
                if width == 8 {
                    for &byte in group_slice {
                        let id = usize::from(byte);
                        if id >= max_id {
                            return Err(CodecError::CorruptBlock {
                                detail: "mini-block packed ID out of anchor bounds",
                            });
                        }
                        total_bytes = total_bytes.checked_add(anchor_len(id)).ok_or(
                            CodecError::CorruptBlock {
                                detail: "WholeDictionary total uncompressed length overflow",
                            },
                        )?;
                    }
                } else {
                    let mut byte_idx = 0usize;
                    let mut bit_buf = 0u64;
                    let mut bits = 0usize;
                    for _ in 0..count {
                        while bits < width && byte_idx < group_slice.len() {
                            bit_buf |= u64::from(group_slice[byte_idx]) << bits;
                            bits += 8;
                            byte_idx += 1;
                        }
                        let id = (bit_buf & mask) as usize;
                        bit_buf >>= width;
                        bits -= width;
                        if id >= max_id {
                            return Err(CodecError::CorruptBlock {
                                detail: "mini-block packed ID out of anchor bounds",
                            });
                        }
                        total_bytes = total_bytes.checked_add(anchor_len(id)).ok_or(
                            CodecError::CorruptBlock {
                                detail: "WholeDictionary total uncompressed length overflow",
                            },
                        )?;
                    }
                }
            }
        }
        Ok(total_bytes as usize)
    }

    fn validate_packed_oob_ids(&self, num_rows: usize, max_id: usize) -> Result<(), CodecError> {
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        for group_idx in 0..self.group_const.len() {
            if self.group_const[group_idx] == PACKED_GROUP {
                let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                self.unpack_group(group_idx, count, &mut group_buf);
                for &id in group_buf.iter().take(count) {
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
    width: usize,
    max_id: usize,
    full_power_of_two: bool,
) -> Result<(), CodecError> {
    if width == 8 {
        if !full_power_of_two && raw_packed.iter().any(|&byte| usize::from(byte) >= max_id) {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed ID out of anchor bounds",
            });
        }
        return Ok(());
    }
    for (group_idx, &const_id) in group_const.iter().enumerate() {
        if const_id == PACKED_GROUP {
            let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
            let total_bits = count * width;
            let trailing_bits = total_bits & 7;
            if trailing_bits != 0 {
                let group_offset = group_offsets[group_idx] as usize;
                let bytes = total_bits.div_ceil(8);
                if (raw_packed[group_offset + bytes - 1] >> trailing_bits) != 0 {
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
                for row_idx in 0..len {
                    let id = if (row_idx / 64) % 2 == 0 {
                        (row_idx % distinct) as u32
                    } else {
                        (distinct - 1) as u32
                    };
                    ids.push(id);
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
                for (row_idx, &expected) in ids.iter().enumerate() {
                    assert_eq!(decoded.get(row_idx), expected, "mismatch at row {row_idx}");
                }
            }
        }
    }

    #[test]
    fn rejects_non_canonical_bit_width_and_oob_ids() {
        let bad_width = |detail| Err(CodecError::CorruptBlock { detail });

        let mut reader = WireReader::new(&[33, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(
            MiniBlockIds::read_wire(&mut reader, 1, 10).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        let ids: Vec<u32> = (0..64).map(|idx| idx % 10).collect();
        let mut wire = Vec::new();
        MiniBlockIds::encode(&ids, 200)
            .unwrap()
            .write_wire(&mut wire);
        assert_eq!(wire[0], 8);
        let mut reader = WireReader::new(&wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut reader, 64, 300).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        // Corrupt a packed 8-bit ID to exceed max_id (200).
        let mut bad_u8_wire = wire.clone();
        *bad_u8_wire.last_mut().unwrap() = 200;
        let mut reader = WireReader::new(&bad_u8_wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut reader, 64, 200).map(|_| ()),
            bad_width("mini-block packed ID out of anchor bounds")
        );

        let mut wire = Vec::new();
        MiniBlockIds::encode(&[5u32; 64], 5)
            .unwrap()
            .write_wire(&mut wire);
        let mut reader = WireReader::new(&wire);
        assert_eq!(
            MiniBlockIds::read_wire(&mut reader, 64, 5).map(|_| ()),
            bad_width("mini-block constant ID out of anchor bounds")
        );
    }

    #[test]
    fn rejects_truncated_before_reserving_large_group_vecs() {
        // 65,536 groups with 1-bit bitmap (8 KiB), but missing the constant IDs (64 KiB+ needed).
        let group_count = 65_536usize;
        let num_rows = group_count * 64;
        let mut wire = Vec::with_capacity(5 + group_count / 8);
        wire.push(0u8); // bit_width = 0 (max_id = 1)
        wire.extend_from_slice(&(group_count as u32).to_le_bytes());
        wire.resize(5 + group_count / 8, 0xFF); // all constant groups, zero bytes left
        let mut reader = WireReader::new(&wire);
        assert!(matches!(
            MiniBlockIds::read_wire(&mut reader, num_rows, 1),
            Err(CodecError::Truncated { .. })
        ));
    }
}
