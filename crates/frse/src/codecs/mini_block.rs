//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, sparse base+exceptions,
//! or bit-packed).

use crate::errors::CodecError;
use crate::util::bitmap::{BITMAP_WORD_BITS, BYTE_BIT_MASK, BYTE_SHIFT};
use crate::util::wire::{WireReader, WireSink};
use crate::util::{low_u32, narrow, shrink_if_oversized};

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

/// High bit of the wire `bit_width` byte signaling the 3-kind (2 bits/group) layout that permits
/// [`GroupKind::Sparse`] groups. When clear (`0`), the classic 1-bit/group layout is used with
/// zero overhead on dense blocks.
const SPARSE_MODE_FLAG: u8 = 0x80;
const GROUP_KIND_PACKED: u8 = 0;
const GROUP_KIND_CONSTANT: u8 = 1;
const GROUP_KIND_SPARSE: u8 = 2;

/// Representation of a single 64-row group inside [`MiniBlockIds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupKind {
    /// All rows in the group share a single dictionary ID.
    Constant(u32),
    /// Row IDs are bit-packed in `packed_data`.
    Packed,
    /// Majority of rows share `base_id`; lanes set in `exc_mask` store bit-packed exception IDs
    /// in `packed_data` (strictly distinct from `base_id`, indexed by `popcnt` of lower lanes).
    Sparse { base_id: u32, exc_mask: u64 },
}

/// 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, sparse base+exceptions,
/// or bit-packed).
#[derive(Debug, Clone)]
pub(crate) struct MiniBlockIds {
    bit_width: u8,
    /// Per-group constant ID, sparse `base_id` (when `group_sparse_mask[g] != 0`), or
    /// `PACKED_GROUP` (`u32::MAX`) for dense bit-packed groups.
    group_const: Vec<u32>,
    /// Per-group 64-bit exception bitmask (`0` for Constant/Packed groups).
    /// Empty when zero groups use `Sparse` (zero memory and branch overhead on dense blocks).
    group_sparse_mask: Vec<u64>,
    /// Byte offsets into `packed_data` per group (empty when all groups are constant).
    group_offsets: Vec<u32>,
    /// Packed bytes padded with +8 trailing zero bytes for branchless 1-load `get()`.
    packed_data: Vec<u8>,
    packed_wire_len: u32,
    id_mask: u32,
}

#[inline]
const fn bit_mask(bit_width: u8) -> u32 {
    match bit_width {
        0 => 0,
        32 => u32::MAX,
        width => (1u32 << width) - 1,
    }
}

/// Minimal bit width able to address `id_count` IDs (`0` when there is at most one ID).
#[inline]
fn id_bit_width(id_count: usize) -> u8 {
    if id_count <= 1 {
        0
    } else {
        narrow(usize::BITS - (id_count - 1).leading_zeros())
    }
}

#[inline]
const fn packed_group_bytes(group_row_count: usize, bit_width: usize) -> usize {
    if bit_width == 8 {
        group_row_count
    } else {
        (group_row_count * bit_width).div_ceil(8)
    }
}

/// Wire bytes of one whole id (a Constant group's id or a Sparse group's base id) at `bit_width`.
/// A width-0 table (one distinct id) still stores each id in one byte, so the floor of 1 is part
/// of the wire format, not a divide-by-zero guard.
#[inline]
pub(crate) const fn id_byte_width(bit_width: usize) -> usize {
    let bytes = bit_width.div_ceil(8);
    if bytes == 0 { 1 } else { bytes }
}

#[inline]
const fn sparse_group_wire_len(exc_count: usize, width: usize, id_bytes: usize) -> usize {
    id_bytes + 8 + packed_group_bytes(exc_count, width)
}

#[inline]
const fn extra_kind_table_bytes(group_count: usize) -> usize {
    group_count.div_ceil(4) - group_count.div_ceil(8)
}

#[inline]
fn decode_le_id(raw: &[u8]) -> u32 {
    let mut id_le = [0u8; 4];
    id_le[..raw.len()].copy_from_slice(raw);
    u32::from_le_bytes(id_le)
}

#[inline]
fn pack_ids_into(ids: impl Iterator<Item = u32>, width: usize, packed_data: &mut Vec<u8>) {
    if width == 8 {
        packed_data.extend(ids.map(narrow::<u8, u32>));
        return;
    }
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    for id in ids {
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

/// Find the dominant ID in a 64-row non-constant group using a 3-slot Misra-Gries heavy-hitter
/// summary (guaranteed to find every ID occurring strictly more than 25% of the group in O(64)
/// register ops with zero heap allocation).
#[inline]
fn find_sparse_candidate(
    slice: &[u32],
    width: usize,
    id_bytes: usize,
) -> Option<(u32, u64, usize)> {
    let group_row_count = slice.len();
    let dense_bytes = packed_group_bytes(group_row_count, width);
    if group_row_count <= 1 || sparse_group_wire_len(1, width, id_bytes) >= dense_bytes {
        return None;
    }

    let mut cands = [0u32; 3];
    let mut counts = [0u8; 3];
    for &id in slice {
        if counts[0] > 0 && cands[0] == id {
            counts[0] += 1;
        } else if counts[1] > 0 && cands[1] == id {
            counts[1] += 1;
        } else if counts[2] > 0 && cands[2] == id {
            counts[2] += 1;
        } else if counts[0] == 0 {
            cands[0] = id;
            counts[0] = 1;
        } else if counts[1] == 0 {
            cands[1] = id;
            counts[1] = 1;
        } else if counts[2] == 0 {
            cands[2] = id;
            counts[2] = 1;
        } else {
            counts[0] -= 1;
            counts[1] -= 1;
            counts[2] -= 1;
        }
    }

    let mut best_id = 0u32;
    let mut best_freq = 0usize;
    for slot in 0..3 {
        if counts[slot] == 0 {
            continue;
        }
        let cand = cands[slot];
        let freq = slice.iter().filter(|&&id| id == cand).count();
        if freq > best_freq || (freq == best_freq && freq > 0 && cand < best_id) {
            best_freq = freq;
            best_id = cand;
        }
    }
    if best_freq == 0 || best_freq >= group_row_count {
        return None;
    }
    let exc_count = group_row_count - best_freq;
    let sparse_bytes = sparse_group_wire_len(exc_count, width, id_bytes);
    if sparse_bytes >= dense_bytes {
        return None;
    }
    let mut exc_mask = 0u64;
    for (lane, &id) in slice.iter().enumerate() {
        if id != best_id {
            exc_mask |= 1u64 << lane;
        }
    }
    Some((best_id, exc_mask, dense_bytes - sparse_bytes))
}

enum GroupPlan {
    Const(u32),
    Packed,
    Sparse { base_id: u32, exc_mask: u64 },
}

struct ParsedMiniBlockWire<'a> {
    bit_width: u8,
    has_sparse: bool,
    group_count: u32,
    id_bytes: u8,
    kind_bytes: &'a [u8],
    const_raw: &'a [u8],
    sparse_raw: &'a [u8],
    raw_packed: &'a [u8],
    has_packed_or_sparse: bool,
}

#[inline]
fn read_group_kind_tag(kind_bytes: &[u8], group_idx: usize, has_sparse: bool) -> u8 {
    if has_sparse {
        (kind_bytes[group_idx >> 2] >> ((group_idx & 3) * 2)) & 0x03
    } else if ((kind_bytes[group_idx >> BYTE_SHIFT] >> (group_idx & BYTE_BIT_MASK)) & 1) != 0 {
        GROUP_KIND_CONSTANT
    } else {
        GROUP_KIND_PACKED
    }
}

/// Pre-validate the mini-block header, kind table, constant/sparse metadata, and packed payload
/// bounds directly on borrowed wire bytes **before** allocating any per-group vectors.
fn parse_and_precheck_wire<'a>(
    reader: &mut WireReader<'a>,
    num_rows: usize,
    id_count: usize,
) -> Result<ParsedMiniBlockWire<'a>, CodecError> {
    let raw_width = reader.read_u8()?;
    let has_sparse = (raw_width & SPARSE_MODE_FLAG) != 0;
    let bit_width = raw_width & !SPARSE_MODE_FLAG;
    if bit_width != id_bit_width(id_count) {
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
    let width = usize::from(bit_width);
    let id_bytes = id_byte_width(width);

    if !has_sparse {
        parse_classic_wire(reader, num_rows, bit_width, group_count, id_bytes)
    } else {
        parse_sparse_wire(reader, num_rows, id_count, bit_width, group_count, id_bytes)
    }
}

fn parse_classic_wire<'a>(
    reader: &mut WireReader<'a>,
    num_rows: usize,
    bit_width: u8,
    group_count: usize,
    id_bytes: usize,
) -> Result<ParsedMiniBlockWire<'a>, CodecError> {
    let width = usize::from(bit_width);
    let const_bitmap = reader.read_bytes(group_count.div_ceil(8))?;
    let tail_bits = group_count & BYTE_BIT_MASK;
    if tail_bits != 0
        && const_bitmap
            .last()
            .is_some_and(|&byte| byte >> tail_bits != 0)
    {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block bitmap has non-zero padding bits",
        });
    }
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
        let last_is_const =
            ((const_bitmap[last_group >> BYTE_SHIFT] >> (last_group & BYTE_BIT_MASK)) & 1) != 0;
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

    let const_bytes = const_group_count
        .checked_mul(id_bytes)
        .ok_or(CodecError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    let required_wire = const_bytes
        .checked_add(4)
        .and_then(|bytes| bytes.checked_add(expected_packed))
        .ok_or(CodecError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    reader.ensure_remaining(required_wire)?;

    let const_raw = reader.read_bytes(const_bytes)?;
    let packed_len = reader.read_u32_le()? as usize;
    if packed_len != expected_packed {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block packed payload length mismatch",
        });
    }
    let raw_packed = reader.read_bytes(packed_len)?;

    Ok(ParsedMiniBlockWire {
        bit_width,
        has_sparse: false,
        group_count: narrow(group_count),
        id_bytes: narrow(id_bytes),
        kind_bytes: const_bitmap,
        const_raw,
        sparse_raw: &[],
        raw_packed,
        has_packed_or_sparse: packed_group_count > 0,
    })
}

fn parse_sparse_wire<'a>(
    reader: &mut WireReader<'a>,
    num_rows: usize,
    id_count: usize,
    bit_width: u8,
    group_count: usize,
    id_bytes: usize,
) -> Result<ParsedMiniBlockWire<'a>, CodecError> {
    let width = usize::from(bit_width);
    if width == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "sparse mini-block mode with zero bit_width",
        });
    }
    let kind_bytes = reader.read_bytes(group_count.div_ceil(4))?;
    let tail_bits = (group_count & 3) * 2;
    if tail_bits != 0
        && kind_bytes
            .last()
            .is_some_and(|&byte| byte >> tail_bits != 0)
    {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block kind table has non-zero padding bits",
        });
    }

    let mut const_group_count = 0usize;
    let mut sparse_group_count = 0usize;
    let mut packed_group_count = 0usize;
    for group_idx in 0..group_count {
        match read_group_kind_tag(kind_bytes, group_idx, true) {
            GROUP_KIND_PACKED => packed_group_count += 1,
            GROUP_KIND_CONSTANT => const_group_count += 1,
            GROUP_KIND_SPARSE => sparse_group_count += 1,
            _ => {
                return Err(CodecError::CorruptBlock {
                    detail: "mini-block kind table contains reserved tag 3",
                });
            }
        }
    }
    if sparse_group_count == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "non-canonical sparse mini-block flag with zero sparse groups",
        });
    }

    let const_bytes = const_group_count
        .checked_mul(id_bytes)
        .ok_or(CodecError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    let sparse_entry_bytes = id_bytes + 8;
    let sparse_meta_bytes =
        sparse_group_count
            .checked_mul(sparse_entry_bytes)
            .ok_or(CodecError::CorruptBlock {
                detail: "mini-block wire size overflow",
            })?;
    let meta_wire = const_bytes
        .checked_add(sparse_meta_bytes)
        .and_then(|bytes| bytes.checked_add(4))
        .ok_or(CodecError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    reader.ensure_remaining(meta_wire)?;

    let const_raw = reader.read_bytes(const_bytes)?;
    let sparse_raw = reader.read_bytes(sparse_meta_bytes)?;
    let expected_packed = precheck_sparse_meta(
        kind_bytes,
        sparse_raw,
        group_count,
        num_rows,
        id_count,
        width,
        id_bytes,
    )?;

    let packed_len = reader.read_u32_le()? as usize;
    if packed_len != expected_packed {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block packed payload length mismatch",
        });
    }
    let raw_packed = reader.read_bytes(packed_len)?;

    Ok(ParsedMiniBlockWire {
        bit_width,
        has_sparse: true,
        group_count: narrow(group_count),
        id_bytes: narrow(id_bytes),
        kind_bytes,
        const_raw,
        sparse_raw,
        raw_packed,
        has_packed_or_sparse: packed_group_count > 0 || sparse_group_count > 0,
    })
}

fn precheck_sparse_meta(
    kind_bytes: &[u8],
    sparse_raw: &[u8],
    group_count: usize,
    num_rows: usize,
    id_count: usize,
    width: usize,
    id_bytes: usize,
) -> Result<usize, CodecError> {
    let sparse_entry_bytes = id_bytes + 8;
    let mut sparse_pos = 0usize;
    let mut expected_packed = 0usize;
    let mut total_sparse_savings = 0usize;
    for group_idx in 0..group_count {
        let group_row_count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        match read_group_kind_tag(kind_bytes, group_idx, true) {
            GROUP_KIND_PACKED => {
                expected_packed = expected_packed
                    .checked_add(packed_group_bytes(group_row_count, width))
                    .ok_or(CodecError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    })?;
            }
            GROUP_KIND_CONSTANT => {}
            GROUP_KIND_SPARSE => {
                let entry = &sparse_raw[sparse_pos..sparse_pos + sparse_entry_bytes];
                sparse_pos += sparse_entry_bytes;
                let base_id = decode_le_id(&entry[..id_bytes]);
                if base_id == PACKED_GROUP || (base_id as usize) >= id_count {
                    return Err(CodecError::CorruptBlock {
                        detail: "mini-block sparse base ID out of anchor bounds",
                    });
                }
                let mut mask_le = [0u8; 8];
                mask_le.copy_from_slice(&entry[id_bytes..id_bytes + 8]);
                let exc_mask = u64::from_le_bytes(mask_le);
                if group_row_count < MINI_BLOCK_ROWS && (exc_mask >> group_row_count) != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "mini-block sparse exc_mask has out-of-range lane bits",
                    });
                }
                let exc_count = exc_mask.count_ones() as usize;
                if exc_count == 0 || exc_count >= group_row_count {
                    return Err(CodecError::CorruptBlock {
                        detail: "non-canonical mini-block sparse exception count",
                    });
                }
                let sparse_bytes = sparse_group_wire_len(exc_count, width, id_bytes);
                let dense_bytes = packed_group_bytes(group_row_count, width);
                if sparse_bytes >= dense_bytes {
                    return Err(CodecError::CorruptBlock {
                        detail: "non-canonical mini-block sparse group is not smaller than packed",
                    });
                }
                total_sparse_savings += dense_bytes - sparse_bytes;
                expected_packed = expected_packed
                    .checked_add(packed_group_bytes(exc_count, width))
                    .ok_or(CodecError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    })?;
            }
            _ => unreachable!("kind tags were validated above"),
        }
    }
    if total_sparse_savings <= extra_kind_table_bytes(group_count) {
        return Err(CodecError::CorruptBlock {
            detail: "non-canonical mini-block sparse layout does not save wire bytes",
        });
    }
    Ok(expected_packed)
}

impl MiniBlockIds {
    /// Encode dictionary IDs into 64-row mini-blocks (constant-run RLE, sparse base+exceptions,
    /// or dense bit-packed).
    ///
    /// Returns `None` if the bit-packed payload would exceed the `u32::MAX` wire length limit.
    #[must_use]
    pub(crate) fn encode(ids: &[u32], id_count: usize) -> Option<Self> {
        // Write-side pair of `read_wire`'s `id < id_count` check. One vectorized O(n) pass over
        // the ids, next to the O(n) dedup that produced them, so it stays on in release.
        if let Some(id_max) = ids.iter().copied().max() {
            assert!(
                (id_max as usize) < id_count,
                "every row id indexes the deduplicated anchors"
            );
        }
        let bit_width = id_bit_width(id_count);
        let width = usize::from(bit_width);
        let id_bytes = id_byte_width(width);
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);

        let mut plans = Vec::with_capacity(group_count);
        let mut sparse_group_count = 0usize;
        let mut total_sparse_savings = 0usize;
        for group_idx in 0..group_count {
            let start = group_idx * MINI_BLOCK_ROWS;
            let end = (start + MINI_BLOCK_ROWS).min(ids.len());
            let slice = &ids[start..end];
            let first = slice[0];
            if width == 0 || slice.iter().all(|&id| id == first) {
                plans.push(GroupPlan::Const(first));
            } else if let Some((base_id, exc_mask, saving)) =
                find_sparse_candidate(slice, width, id_bytes)
            {
                sparse_group_count += 1;
                total_sparse_savings += saving;
                plans.push(GroupPlan::Sparse { base_id, exc_mask });
            } else {
                plans.push(GroupPlan::Packed);
            }
        }

        let use_sparse =
            sparse_group_count > 0 && total_sparse_savings > extra_kind_table_bytes(group_count);

        let mut group_const = Vec::with_capacity(group_count);
        let mut group_sparse_mask = if use_sparse {
            Vec::with_capacity(group_count)
        } else {
            Vec::new()
        };
        let mut group_offsets: Vec<u32> = Vec::new();
        let mut packed_data = Vec::new();

        for (group_idx, plan) in plans.into_iter().enumerate() {
            let start = group_idx * MINI_BLOCK_ROWS;
            let end = (start + MINI_BLOCK_ROWS).min(ids.len());
            match plan {
                GroupPlan::Const(first) => {
                    group_const.push(first);
                    if use_sparse {
                        group_sparse_mask.push(0);
                    }
                    if !group_offsets.is_empty() {
                        group_offsets.push(0);
                    }
                }
                GroupPlan::Sparse { base_id, exc_mask } if use_sparse => {
                    if group_offsets.is_empty() {
                        group_offsets.reserve_exact(group_count);
                        group_offsets.resize(group_idx, 0);
                    }
                    let group_offset = u32::try_from(packed_data.len()).ok()?;
                    group_const.push(base_id);
                    group_sparse_mask.push(exc_mask);
                    group_offsets.push(group_offset);
                    let slice = &ids[start..end];
                    pack_ids_into(
                        slice.iter().enumerate().filter_map(|(lane, &id)| {
                            (((exc_mask >> lane) & 1) != 0).then_some(id)
                        }),
                        width,
                        &mut packed_data,
                    );
                }
                GroupPlan::Packed | GroupPlan::Sparse { .. } => {
                    if group_offsets.is_empty() {
                        group_offsets.reserve_exact(group_count);
                        group_offsets.resize(group_idx, 0);
                    }
                    let group_offset = u32::try_from(packed_data.len()).ok()?;
                    group_const.push(PACKED_GROUP);
                    if use_sparse {
                        group_sparse_mask.push(0);
                    }
                    group_offsets.push(group_offset);
                    pack_ids_into(ids[start..end].iter().copied(), width, &mut packed_data);
                }
            }
        }
        let Ok(packed_wire_len) = u32::try_from(packed_data.len()) else {
            return None;
        };
        if packed_wire_len > 0 {
            packed_data.resize(packed_wire_len as usize + 8, 0);
            shrink_if_oversized(&mut packed_data);
        }
        Some(Self {
            bit_width,
            group_const,
            group_sparse_mask,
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
        } else if !self.group_sparse_mask.is_empty() {
            let exc_mask = self.group_sparse_mask[group_idx];
            if exc_mask != 0 {
                GroupKind::Sparse {
                    base_id: const_id,
                    exc_mask,
                }
            } else {
                GroupKind::Constant(const_id)
            }
        } else {
            GroupKind::Constant(const_id)
        }
    }

    /// Borrow the raw packed bytes for an 8-bit group `group_idx` of length `count`.
    #[inline(always)]
    pub(crate) fn packed_u8_group(&self, group_idx: usize, group_row_count: usize) -> &[u8] {
        let group_start = self.group_offsets[group_idx] as usize;
        &self.packed_data[group_start..group_start + group_row_count]
    }

    #[inline(always)]
    fn read_packed_lane(&self, group_idx: usize, packed_lane: usize) -> u32 {
        let width = usize::from(self.bit_width);
        if width == 8 {
            return u32::from(
                self.packed_data[self.group_offsets[group_idx] as usize + packed_lane],
            );
        }
        let bit_offset = packed_lane * width;
        let group_start = self.group_offsets[group_idx] as usize + (bit_offset >> BYTE_SHIFT);
        let shift = bit_offset & BYTE_BIT_MASK;
        let packed = &self.packed_data;
        let word = u64::from_le_bytes([
            packed[group_start],
            packed[group_start + 1],
            packed[group_start + 2],
            packed[group_start + 3],
            packed[group_start + 4],
            packed[group_start + 5],
            packed[group_start + 6],
            packed[group_start + 7],
        ]);
        low_u32(word >> shift) & self.id_mask
    }

    /// Look up the dictionary ID for `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub(crate) fn get(&self, row_id: usize) -> u32 {
        let group_idx = row_id >> MINI_BLOCK_ROW_SHIFT;
        let const_id = self.group_const[group_idx];
        let lane = row_id & MINI_BLOCK_ROW_MASK;
        let packed_lane = if const_id != PACKED_GROUP {
            if self.group_sparse_mask.is_empty() {
                return const_id;
            }
            let exc_mask = self.group_sparse_mask[group_idx];
            let lane_bit = 1u64 << lane;
            if (exc_mask & lane_bit) == 0 {
                return const_id;
            }
            (exc_mask & (lane_bit - 1)).count_ones() as usize
        } else {
            lane
        };
        self.read_packed_lane(group_idx, packed_lane)
    }

    /// Unpack `count` bit-packed values from `group_idx` into `buf[..count]` (zero heap allocation).
    ///
    /// Used for both full `GroupKind::Packed` groups (`count` rows) and the `k` exception IDs of a
    /// `GroupKind::Sparse` group (`count == exc_mask.count_ones()`).
    #[inline(always)]
    pub(crate) fn unpack_group(
        &self,
        group_idx: usize,
        group_row_count: usize,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let width = usize::from(self.bit_width);
        let group_start = self.group_offsets[group_idx] as usize;
        if width == 8 {
            for (dst, &src) in buf
                .iter_mut()
                .zip(&self.packed_data[group_start..group_start + group_row_count])
            {
                *dst = u32::from(src);
            }
            return;
        }
        let mask = self.id_mask;
        if width <= 12
            && group_row_count == MINI_BLOCK_ROWS
            && group_start + 8 <= self.packed_data.len()
        {
            let data = &self.packed_data[group_start..];
            let mut bit_pos = 0usize;
            for lane in (0..MINI_BLOCK_ROWS).step_by(4) {
                let byte_offset = bit_pos >> BYTE_SHIFT;
                let shift = bit_pos & BYTE_BIT_MASK;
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
                buf[lane] = low_u32(word) & mask;
                buf[lane + 1] = low_u32(word >> width) & mask;
                buf[lane + 2] = low_u32(word >> (width * 2)) & mask;
                buf[lane + 3] = low_u32(word >> (width * 3)) & mask;
                bit_pos += width * 4;
            }
            return;
        }
        let mut byte_idx = group_start;
        let mut bit_buf = 0u64;
        let mut bits = 0usize;
        for slot in buf.iter_mut().take(group_row_count) {
            while bits < width && byte_idx < self.packed_data.len() {
                bit_buf |= u64::from(self.packed_data[byte_idx]) << bits;
                bits += 8;
                byte_idx += 1;
            }
            *slot = low_u32(bit_buf) & mask;
            bit_buf >>= width;
            bits -= width;
        }
    }

    /// Unpack only the `exc_count` (`exc_mask.count_ones()`) exception IDs of a `GroupKind::Sparse`
    /// group into `buf[..exc_count]` in ascending lane order (zero heap allocation).
    #[inline(always)]
    pub(crate) fn unpack_sparse_exceptions(
        &self,
        group_idx: usize,
        exc_count: usize,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        self.unpack_group(group_idx, exc_count, buf);
    }

    /// Materialize all `count` dictionary IDs of a `GroupKind::Sparse` group into `buf[..count]`.
    #[inline(always)]
    pub(crate) fn unpack_sparse_group(
        &self,
        group_idx: usize,
        group_row_count: usize,
        base_id: u32,
        exc_mask: u64,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let mut exc_buf = [0u32; MINI_BLOCK_ROWS];
        let exc_count = exc_mask.count_ones() as usize;
        self.unpack_sparse_exceptions(group_idx, exc_count, &mut exc_buf);
        buf[..group_row_count].fill(base_id);
        let mut mask = exc_mask;
        let mut exc_idx = 0usize;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            buf[lane] = exc_buf[exc_idx];
            exc_idx += 1;
            mask &= mask - 1;
        }
    }

    /// Materialize all `count` dictionary IDs of group `group_idx` (of kind `kind`, as returned by
    /// [`Self::group_kind`]) into `buf[..count]`.
    #[inline(always)]
    pub(crate) fn unpack_group_ids(
        &self,
        group_idx: usize,
        group_row_count: usize,
        kind: GroupKind,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        match kind {
            GroupKind::Constant(const_id) => buf[..group_row_count].fill(const_id),
            GroupKind::Packed => self.unpack_group(group_idx, group_row_count, buf),
            GroupKind::Sparse { base_id, exc_mask } => {
                self.unpack_sparse_group(group_idx, group_row_count, base_id, exc_mask, buf);
            }
        }
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        let group_count = self.group_const.len();
        let id_bytes = id_byte_width(usize::from(self.bit_width));
        if self.group_sparse_mask.is_empty() {
            out.push_byte(self.bit_width);
            out.write_u32_le(narrow(group_count));
            let bitmap_bytes = group_count.div_ceil(8);
            for byte_idx in 0..bitmap_bytes {
                let mut byte = 0u8;
                let base_group = byte_idx * 8;
                for bit in 0..8 {
                    if base_group + bit < group_count
                        && self.group_const[base_group + bit] != PACKED_GROUP
                    {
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
            out.write_u32_le(self.packed_wire_len);
            out.extend_bytes(&self.packed_data[..self.packed_wire_len as usize]);
            return;
        }

        out.push_byte(self.bit_width | SPARSE_MODE_FLAG);
        out.write_u32_le(narrow(group_count));
        let kind_table_bytes = group_count.div_ceil(4);
        for byte_idx in 0..kind_table_bytes {
            let mut byte = 0u8;
            let base_group = byte_idx * 4;
            for slot in 0..4 {
                let g = base_group + slot;
                if g < group_count {
                    let tag = if self.group_const[g] == PACKED_GROUP {
                        GROUP_KIND_PACKED
                    } else if self.group_sparse_mask[g] != 0 {
                        GROUP_KIND_SPARSE
                    } else {
                        GROUP_KIND_CONSTANT
                    };
                    byte |= tag << (slot * 2);
                }
            }
            out.push_byte(byte);
        }
        for (g, &const_id) in self.group_const.iter().enumerate() {
            if const_id != PACKED_GROUP && self.group_sparse_mask[g] == 0 {
                out.extend_bytes(&const_id.to_le_bytes()[..id_bytes]);
            }
        }
        for (g, &exc_mask) in self.group_sparse_mask.iter().enumerate() {
            if exc_mask != 0 {
                out.extend_bytes(&self.group_const[g].to_le_bytes()[..id_bytes]);
                out.extend_bytes(&exc_mask.to_le_bytes());
            }
        }
        out.write_u32_le(self.packed_wire_len);
        out.extend_bytes(&self.packed_data[..self.packed_wire_len as usize]);
    }

    /// Deserialize and fully validate a `MiniBlockIds` array from `reader`.
    ///
    /// Every constant, sparse base, sparse exception, and bit-packed dictionary ID is verified to
    /// be strictly less than `id_count` (and sparse exceptions strictly distinct from `base_id`).
    /// Wire length is verified before allocating per-group metadata so malformed inputs cannot
    /// trigger oversized reservations.
    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        num_rows: usize,
        id_count: usize,
    ) -> Result<Self, CodecError> {
        let ParsedMiniBlockWire {
            bit_width,
            has_sparse,
            group_count,
            id_bytes,
            kind_bytes,
            const_raw,
            sparse_raw,
            raw_packed,
            has_packed_or_sparse,
        } = parse_and_precheck_wire(reader, num_rows, id_count)?;
        let group_count = group_count as usize;
        let id_bytes = usize::from(id_bytes);
        let width = usize::from(bit_width);
        let sparse_entry_bytes = id_bytes + 8;

        let mut group_const = Vec::with_capacity(group_count);
        let mut group_sparse_mask = if has_sparse {
            Vec::with_capacity(group_count)
        } else {
            Vec::new()
        };
        let mut group_offsets = if has_packed_or_sparse {
            Vec::with_capacity(group_count)
        } else {
            Vec::new()
        };
        let mut const_pos = 0usize;
        let mut sparse_pos = 0usize;
        let mut packed_offset = 0usize;

        for group_idx in 0..group_count {
            let group_row_count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
            match read_group_kind_tag(kind_bytes, group_idx, has_sparse) {
                GROUP_KIND_CONSTANT => {
                    let id = decode_le_id(&const_raw[const_pos..const_pos + id_bytes]);
                    const_pos += id_bytes;
                    if id == PACKED_GROUP || (id as usize) >= id_count {
                        return Err(CodecError::CorruptBlock {
                            detail: "mini-block constant ID out of anchor bounds",
                        });
                    }
                    group_const.push(id);
                    if has_sparse {
                        group_sparse_mask.push(0);
                    }
                    if has_packed_or_sparse {
                        group_offsets.push(0);
                    }
                }
                GROUP_KIND_SPARSE => {
                    let entry = &sparse_raw[sparse_pos..sparse_pos + sparse_entry_bytes];
                    sparse_pos += sparse_entry_bytes;
                    let base_id = decode_le_id(&entry[..id_bytes]);
                    let mut mask_le = [0u8; 8];
                    mask_le.copy_from_slice(&entry[id_bytes..id_bytes + 8]);
                    let exc_mask = u64::from_le_bytes(mask_le);
                    let exc_count = exc_mask.count_ones() as usize;
                    let offset_u32 =
                        u32::try_from(packed_offset).map_err(|_| CodecError::CorruptBlock {
                            detail: "mini-block packed offset overflow",
                        })?;
                    group_const.push(base_id);
                    group_sparse_mask.push(exc_mask);
                    group_offsets.push(offset_u32);
                    packed_offset += packed_group_bytes(exc_count, width);
                }
                GROUP_KIND_PACKED => {
                    let offset_u32 =
                        u32::try_from(packed_offset).map_err(|_| CodecError::CorruptBlock {
                            detail: "mini-block packed offset overflow",
                        })?;
                    group_const.push(PACKED_GROUP);
                    if has_sparse {
                        group_sparse_mask.push(0);
                    }
                    group_offsets.push(offset_u32);
                    packed_offset += packed_group_bytes(group_row_count, width);
                }
                _ => unreachable!("kind tags were validated above"),
            }
        }
        if packed_offset != raw_packed.len() {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed groups do not cover the packed payload",
            });
        }

        let full_power_of_two = width > 0 && (1u64 << width) == (id_count as u64);
        validate_raw_packed_groups(
            raw_packed,
            &group_const,
            &group_sparse_mask,
            &group_offsets,
            num_rows,
            width,
            id_count,
        )?;

        let packed_len = raw_packed.len();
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
            group_sparse_mask,
            group_offsets,
            packed_data,
            packed_wire_len: narrow(packed_len),
            id_mask: bit_mask(bit_width),
        };
        if has_sparse || (!full_power_of_two && width != 8) {
            mini.validate_packed_and_sparse_ids(num_rows, id_count, full_power_of_two)?;
        }
        Ok(mini)
    }

    /// Sum uncompressed row lengths directly from borrowed `MiniBlockIds` wire bytes with **zero
    /// heap allocation** (used by [`FrseBlockRef::total_raw_bytes`](crate::FrseBlockRef::total_raw_bytes)).
    pub(crate) fn sum_wire_lengths(
        reader: &mut WireReader<'_>,
        num_rows: usize,
        id_count: usize,
        anchor_len: impl Fn(usize) -> Result<u32, CodecError>,
    ) -> Result<u32, CodecError> {
        let ParsedMiniBlockWire {
            bit_width,
            has_sparse,
            group_count,
            id_bytes,
            kind_bytes,
            const_raw,
            sparse_raw,
            raw_packed,
            ..
        } = parse_and_precheck_wire(reader, num_rows, id_count)?;
        let group_count = group_count as usize;
        let id_bytes = usize::from(id_bytes);
        let width = usize::from(bit_width);
        let sparse_entry_bytes = id_bytes + 8;

        let mut total_bytes = 0u32;
        let mut const_pos = 0usize;
        let mut sparse_pos = 0usize;
        let mut packed_pos = 0usize;
        for group_idx in 0..group_count {
            let group_row_count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
            match read_group_kind_tag(kind_bytes, group_idx, has_sparse) {
                GROUP_KIND_CONSTANT => {
                    let id = decode_le_id(&const_raw[const_pos..const_pos + id_bytes]);
                    const_pos += id_bytes;
                    if id == PACKED_GROUP || (id as usize) >= id_count {
                        return Err(CodecError::CorruptBlock {
                            detail: "mini-block constant ID out of anchor bounds",
                        });
                    }
                    let group_bytes = anchor_len(id as usize)?
                        .checked_mul(narrow(group_row_count))
                        .ok_or(CodecError::CorruptBlock {
                            detail: "WholeDictionary total uncompressed length overflow",
                        })?;
                    total_bytes =
                        total_bytes
                            .checked_add(group_bytes)
                            .ok_or(CodecError::CorruptBlock {
                                detail: "WholeDictionary total uncompressed length overflow",
                            })?;
                }
                GROUP_KIND_SPARSE => {
                    let entry = &sparse_raw[sparse_pos..sparse_pos + sparse_entry_bytes];
                    sparse_pos += sparse_entry_bytes;
                    let base_id = decode_le_id(&entry[..id_bytes]);
                    let mut mask_le = [0u8; 8];
                    mask_le.copy_from_slice(&entry[id_bytes..id_bytes + 8]);
                    let exc_mask = u64::from_le_bytes(mask_le);
                    let exc_count = exc_mask.count_ones() as usize;
                    let base_count = group_row_count - exc_count;
                    let base_bytes = anchor_len(base_id as usize)?
                        .checked_mul(narrow(base_count))
                        .ok_or(CodecError::CorruptBlock {
                            detail: "WholeDictionary total uncompressed length overflow",
                        })?;
                    total_bytes =
                        total_bytes
                            .checked_add(base_bytes)
                            .ok_or(CodecError::CorruptBlock {
                                detail: "WholeDictionary total uncompressed length overflow",
                            })?;
                    let group_bytes = packed_group_bytes(exc_count, width);
                    let group_slice = &raw_packed[packed_pos..packed_pos + group_bytes];
                    packed_pos += group_bytes;
                    total_bytes = sum_packed_slice_lengths(
                        group_slice,
                        exc_count,
                        bit_width,
                        id_count,
                        Some(base_id as usize),
                        total_bytes,
                        &anchor_len,
                    )?;
                }
                GROUP_KIND_PACKED => {
                    let group_bytes = packed_group_bytes(group_row_count, width);
                    let group_slice = &raw_packed[packed_pos..packed_pos + group_bytes];
                    packed_pos += group_bytes;
                    total_bytes = sum_packed_slice_lengths(
                        group_slice,
                        group_row_count,
                        bit_width,
                        id_count,
                        None,
                        total_bytes,
                        &anchor_len,
                    )?;
                }
                _ => unreachable!("kind tags were validated above"),
            }
        }
        Ok(total_bytes)
    }

    fn validate_packed_and_sparse_ids(
        &self,
        num_rows: usize,
        id_count: usize,
        full_power_of_two: bool,
    ) -> Result<(), CodecError> {
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        let check_packed = !full_power_of_two && self.bit_width != 8;
        for group_idx in 0..self.group_const.len() {
            match self.group_kind(group_idx) {
                GroupKind::Constant(_) => {}
                GroupKind::Packed if check_packed => {
                    let group_row_count =
                        (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                    self.unpack_group(group_idx, group_row_count, &mut group_buf);
                    for &id in group_buf.iter().take(group_row_count) {
                        if (id as usize) >= id_count {
                            return Err(CodecError::CorruptBlock {
                                detail: "mini-block packed ID out of anchor bounds",
                            });
                        }
                    }
                }
                GroupKind::Packed => {}
                GroupKind::Sparse { base_id, exc_mask } => {
                    let exc_count = exc_mask.count_ones() as usize;
                    self.unpack_sparse_exceptions(group_idx, exc_count, &mut group_buf);
                    for &id in group_buf.iter().take(exc_count) {
                        if (id as usize) >= id_count {
                            return Err(CodecError::CorruptBlock {
                                detail: "mini-block sparse exception ID out of anchor bounds",
                            });
                        }
                        if id == base_id {
                            return Err(CodecError::CorruptBlock {
                                detail: "non-canonical mini-block sparse exception equals base_id",
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn sum_packed_slice_lengths(
    group_slice: &[u8],
    group_row_count: usize,
    bit_width: u8,
    id_count: usize,
    forbidden_base_id: Option<usize>,
    mut total_bytes: u32,
    anchor_len: &impl Fn(usize) -> Result<u32, CodecError>,
) -> Result<u32, CodecError> {
    let width = usize::from(bit_width);
    let mask = bit_mask(bit_width);
    if width == 8 {
        for &byte in group_slice {
            let id = usize::from(byte);
            if id >= id_count {
                return Err(CodecError::CorruptBlock {
                    detail: if forbidden_base_id.is_some() {
                        "mini-block sparse exception ID out of anchor bounds"
                    } else {
                        "mini-block packed ID out of anchor bounds"
                    },
                });
            }
            if forbidden_base_id == Some(id) {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical mini-block sparse exception equals base_id",
                });
            }
            total_bytes =
                total_bytes
                    .checked_add(anchor_len(id)?)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "WholeDictionary total uncompressed length overflow",
                    })?;
        }
        return Ok(total_bytes);
    }

    let trailing_bits = (group_row_count * width) & BYTE_BIT_MASK;
    if trailing_bits != 0
        && group_slice
            .last()
            .is_some_and(|&byte| (byte >> trailing_bits) != 0)
    {
        return Err(CodecError::CorruptBlock {
            detail: "mini-block packed group has non-zero padding bits",
        });
    }

    let mut byte_idx = 0usize;
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    for _ in 0..group_row_count {
        while bits < width && byte_idx < group_slice.len() {
            bit_buf |= u64::from(group_slice[byte_idx]) << bits;
            bits += 8;
            byte_idx += 1;
        }
        let id = (low_u32(bit_buf) & mask) as usize;
        bit_buf >>= width;
        bits -= width;
        if id >= id_count {
            return Err(CodecError::CorruptBlock {
                detail: if forbidden_base_id.is_some() {
                    "mini-block sparse exception ID out of anchor bounds"
                } else {
                    "mini-block packed ID out of anchor bounds"
                },
            });
        }
        if forbidden_base_id == Some(id) {
            return Err(CodecError::CorruptBlock {
                detail: "non-canonical mini-block sparse exception equals base_id",
            });
        }
        total_bytes = total_bytes
            .checked_add(anchor_len(id)?)
            .ok_or(CodecError::CorruptBlock {
                detail: "WholeDictionary total uncompressed length overflow",
            })?;
    }
    Ok(total_bytes)
}

/// Reject non-zero trailing padding bits on partial packed/sparse groups and out-of-bounds 8-bit
/// IDs before allocating the padded payload buffer.
fn validate_raw_packed_groups(
    raw_packed: &[u8],
    group_const: &[u32],
    group_sparse_mask: &[u64],
    group_offsets: &[u32],
    num_rows: usize,
    width: usize,
    id_count: usize,
) -> Result<(), CodecError> {
    if width == 8 {
        if id_count < 256 && raw_packed.iter().any(|&byte| usize::from(byte) >= id_count) {
            return Err(CodecError::CorruptBlock {
                detail: "mini-block packed ID out of anchor bounds",
            });
        }
        return Ok(());
    }
    for (group_idx, &const_id) in group_const.iter().enumerate() {
        let group_row_count = if const_id == PACKED_GROUP {
            (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS)
        } else if !group_sparse_mask.is_empty() && group_sparse_mask[group_idx] != 0 {
            group_sparse_mask[group_idx].count_ones() as usize
        } else {
            continue;
        };
        let total_bits = group_row_count * width;
        let trailing_bits = total_bits & BYTE_BIT_MASK;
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
                assert_eq!(wire.len() as u64, counter.written_bytes());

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

    fn build_mixed_sparse_ids(distinct: usize, len: usize) -> Vec<u32> {
        let mut ids = vec![0u32; len];
        for group_idx in 0..len.div_ceil(64) {
            let start = group_idx * 64;
            let end = (start + 64).min(len);
            let group_row_count = end - start;
            match group_idx % 3 {
                0 => {
                    for (idx, lane) in [2usize, 17, 61].into_iter().enumerate() {
                        if lane < group_row_count {
                            ids[start + lane] = ((idx + 1) % distinct).max(1) as u32;
                        }
                    }
                }
                1 => {
                    let last_id = (distinct - 1) as u32;
                    ids[start..end].fill(last_id);
                    if group_row_count > 5 {
                        ids[start + 5] = 0;
                    }
                    if group_row_count > 40 {
                        ids[start + 40] = (distinct / 2) as u32;
                    }
                }
                _ if group_idx == 2 => {
                    for (lane, slot) in ids[start..end].iter_mut().enumerate() {
                        *slot = ((lane * 7 + 3) % distinct) as u32;
                    }
                }
                _ => ids[start..end].fill((distinct / 3) as u32),
            }
        }
        ids
    }

    #[test]
    fn sparse_groups_roundtrip_and_shrink_wire_size() {
        for distinct in [8usize, 256, 1000, 70_000] {
            for len in [64usize, 128, 195, 320] {
                let ids = build_mixed_sparse_ids(distinct, len);
                let mini = MiniBlockIds::encode(&ids, distinct).unwrap();
                assert!(
                    matches!(mini.group_kind(0), GroupKind::Sparse { base_id: 0, .. }),
                    "group 0 should encode as Sparse for distinct={distinct}, len={len}"
                );

                let mut wire = Vec::new();
                mini.write_wire(&mut wire);
                assert_ne!(wire[0] & SPARSE_MODE_FLAG, 0);
                let mut counter = CountingSink::default();
                mini.write_wire(&mut counter);
                assert_eq!(wire.len() as u64, counter.written_bytes());

                // Verify strict wire savings over naive dense packing.
                let width = usize::from(id_bit_width(distinct));
                let dense_wire_est = 1 + 4 + len.div_ceil(64).div_ceil(8) + 4 + (len * width) / 8;
                assert!(
                    wire.len() < dense_wire_est,
                    "sparse wire ({}) should beat dense ({}) for distinct={distinct}, len={len}",
                    wire.len(),
                    dense_wire_est
                );

                let mut reader = WireReader::new(&wire);
                let decoded = MiniBlockIds::read_wire(&mut reader, len, distinct).unwrap();
                assert!(reader.finish().is_ok());

                // Verify O(1) get(), unpack_sparse_group(), and sum_wire_lengths().
                for (row_idx, &expected) in ids.iter().enumerate() {
                    assert_eq!(decoded.get(row_idx), expected);
                }
                let mut buf = [0u32; MINI_BLOCK_ROWS];
                for group_idx in 0..decoded.group_count() {
                    let start = group_idx * MINI_BLOCK_ROWS;
                    let group_row_count = (len - start).min(MINI_BLOCK_ROWS);
                    match decoded.group_kind(group_idx) {
                        GroupKind::Constant(c) => {
                            assert!(
                                ids[start..start + group_row_count]
                                    .iter()
                                    .all(|&id| id == c)
                            );
                        }
                        GroupKind::Packed => {
                            decoded.unpack_group(group_idx, group_row_count, &mut buf);
                            assert_eq!(
                                &buf[..group_row_count],
                                &ids[start..start + group_row_count]
                            );
                        }
                        GroupKind::Sparse { base_id, exc_mask } => {
                            decoded.unpack_sparse_group(
                                group_idx,
                                group_row_count,
                                base_id,
                                exc_mask,
                                &mut buf,
                            );
                            assert_eq!(
                                &buf[..group_row_count],
                                &ids[start..start + group_row_count]
                            );
                        }
                    }
                }
                let expected_sum: usize = ids.iter().map(|&id| (id as usize % 19) + 1).sum();
                let mut sum_reader = WireReader::new(&wire);
                let actual_sum =
                    MiniBlockIds::sum_wire_lengths(&mut sum_reader, len, distinct, |id| {
                        Ok(((id % 19) + 1) as u32)
                    })
                    .unwrap();
                assert!(sum_reader.finish().is_ok());
                assert_eq!(actual_sum as usize, expected_sum);
            }
        }
    }

    #[test]
    fn rejects_non_canonical_sparse_wire_variants() {
        let err = |detail| Err(CodecError::CorruptBlock { detail });

        // Build a valid 1-group sparse wire block: distinct=1000 (width=10, id_bytes=2),
        // 64 rows, base_id=0, 2 exceptions at lanes 1 and 2 with IDs 7 and 9.
        let mut ids = vec![0u32; 64];
        ids[1] = 7;
        ids[2] = 9;
        let mini = MiniBlockIds::encode(&ids, 1000).unwrap();
        let mut valid_wire = Vec::new();
        mini.write_wire(&mut valid_wire);
        assert_eq!(valid_wire[0], 10 | SPARSE_MODE_FLAG);

        // 1. Reserved tag 3 in kind table.
        let mut bad = valid_wire.clone();
        bad[5] = 0x03;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad), 64, 1000).map(|_| ()),
            err("mini-block kind table contains reserved tag 3")
        );

        // 2. Non-zero trailing padding bits in kind table.
        let mut bad = valid_wire.clone();
        bad[5] |= 0x04;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad), 64, 1000).map(|_| ()),
            err("mini-block kind table has non-zero padding bits")
        );

        // 3. SPARSE_MODE_FLAG set with zero sparse groups (change group 0 to Const).
        let bad_zero_sparse = vec![
            10 | SPARSE_MODE_FLAG,
            1,
            0,
            0,
            0,
            GROUP_KIND_CONSTANT,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad_zero_sparse), 64, 1000).map(|_| ()),
            err("non-canonical sparse mini-block flag with zero sparse groups")
        );

        // 4. Sparse exception equal to base_id (0).
        let mut bad = valid_wire.clone();
        let packed_start = bad.len() - 3; // 2 * 10 bits = 20 bits -> 3 bytes
        bad[packed_start] = 0;
        bad[packed_start + 1] &= !0x03; // first 10-bit exception -> 0 == base_id
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad), 64, 1000).map(|_| ()),
            err("non-canonical mini-block sparse exception equals base_id")
        );
        assert_eq!(
            MiniBlockIds::sum_wire_lengths(&mut WireReader::new(&bad), 64, 1000, |_| Ok(1))
                .map(|_| ()),
            err("non-canonical mini-block sparse exception equals base_id")
        );

        // 5. Out-of-range lane bit in exc_mask on a partial tail group (count = 30).
        let mut tail_ids = vec![0u32; 30];
        tail_ids[1] = 5;
        let tail_mini = MiniBlockIds::encode(&tail_ids, 1000).unwrap();
        let mut tail_wire = Vec::new();
        tail_mini.write_wire(&mut tail_wire);
        assert_ne!(tail_wire[0] & SPARSE_MODE_FLAG, 0);
        // Set bit 63 in exc_mask (located at offset 6 + 2 = 8..16).
        tail_wire[15] |= 0x80;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&tail_wire), 30, 1000).map(|_| ()),
            err("mini-block sparse exc_mask has out-of-range lane bits")
        );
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

        // The encoder asserts `id < distinct`, so corrupt a valid constant group's ID instead:
        // `bit_width (1) | group_count (4) | const bitmap (1) | const ID (1) | packed_len (4)`.
        let mut wire = Vec::new();
        MiniBlockIds::encode(&[4u32; 64], 5)
            .unwrap()
            .write_wire(&mut wire);
        assert_eq!(wire[6], 4);
        wire[6] = 5;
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
