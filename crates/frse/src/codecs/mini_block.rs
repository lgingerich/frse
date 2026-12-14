//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, sparse base+exceptions,
//! or bit-packed).

use std::cmp::Ordering;
use std::ops::Range;

use crate::config::BLOCK_UNCOMPRESSED_BYTES_MAX;
use crate::errors::FrseError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BYTE_BIT_MASK, BYTE_SHIFT, word_tail_mask,
};
use crate::util::{low_u32, narrow};

/// Number of rows per [`MiniBlockIds`] group (`2^MINI_BLOCK_ROW_SHIFT == 64`).
///
/// Matches [`BITMAP_WORD_BITS`] (`64`) so whole-dictionary filters, hashes, and zone maps
/// process one mini-block group per `u64` bitmap word.
pub(crate) const MINI_BLOCK_ROWS: usize = 64;
/// Base-2 logarithm of [`MINI_BLOCK_ROWS`] (`row_id >> MINI_BLOCK_ROW_SHIFT` gives `group_index`).
const MINI_BLOCK_ROW_SHIFT: usize = 6;
/// Bitmask for a row's lane inside its [`MINI_BLOCK_ROWS`]-row group (`MINI_BLOCK_ROWS - 1`).
const MINI_BLOCK_ROW_MASK: usize = MINI_BLOCK_ROWS - 1;

const _: () = assert!(MINI_BLOCK_ROWS == (1usize << MINI_BLOCK_ROW_SHIFT));
const _: () = assert!(MINI_BLOCK_ROW_MASK == MINI_BLOCK_ROWS - 1);
const _: () = assert!(MINI_BLOCK_ROWS == BITMAP_WORD_BITS);
const _: () = assert!(MINI_BLOCK_ROWS.is_multiple_of(4));

/// Dispatch a runtime `bit_width` in `2..=8` to a compile-time `const $width: usize` so callers
/// monomorphize `MiniBlockIds::unpack_group_u8_const` / `unpack_group_u32_const` once outside their
/// per-group loop.
macro_rules! dispatch_u8_width {
    ($bit_width:expr, $width:ident => $body:expr) => {
        match $bit_width {
            2 => {
                const $width: usize = 2;
                $body
            }
            3 => {
                const $width: usize = 3;
                $body
            }
            4 => {
                const $width: usize = 4;
                $body
            }
            5 => {
                const $width: usize = 5;
                $body
            }
            6 => {
                const $width: usize = 6;
                $body
            }
            7 => {
                const $width: usize = 7;
                $body
            }
            8 => {
                const $width: usize = 8;
                $body
            }
            _ => unreachable!("dispatch_u8_width requires bit_width in 2..=8"),
        }
    };
}

/// Rows in group `group_index` of a `row_count`-row block: [`MINI_BLOCK_ROWS`], or fewer for the
/// last group.
#[inline]
#[must_use]
pub(crate) const fn group_row_count(row_count: usize, group_index: usize) -> usize {
    let group_start = group_index * MINI_BLOCK_ROWS;
    assert!(
        group_start < row_count,
        "every group holds at least one row"
    );
    let rows_left = row_count - group_start;
    if rows_left < MINI_BLOCK_ROWS {
        rows_left
    } else {
        MINI_BLOCK_ROWS
    }
}

/// Internal sentinel indicating a 64-row group is bit-packed in `packed_data`.
const PACKED_GROUP: u32 = u32::MAX;

/// Bit 31 of `group_constant[g]` marks a `Sparse` group whose `base_id` is in bits `0..31` and
/// whose 8-byte `u64` exception bitmask is stored inline at `packed_data[group_offsets[g]..+8]`.
const SPARSE_FLAG: u32 = 1u32 << 31;

// Proof that bit 31 of every valid dictionary ID is 0 under `BLOCK_UNCOMPRESSED_BYTES_MAX` (4 GiB):
// Packing the maximum number of distinct byte strings into 4 GiB uses all strings of length 0..=3
// first (1 + 256 + 65_536 + 16_777_216 = 16_843_009 strings taking 50_462_976 bytes), then fills
// the remaining bytes with 4-byte strings (1_061_126_079 strings). Total distinct strings is
// 1_077_969_088 < 0x7FFF_FFFF (2_147_483_647), so `base_id | SPARSE_FLAG` never collides with
// `PACKED_GROUP` (`u32::MAX`) and every constant ID has bit 31 clear.
const _: () = {
    let max_bytes = BLOCK_UNCOMPRESSED_BYTES_MAX as u64;
    let short_count: u64 = 1 + 256 + 65_536 + 16_777_216;
    let short_bytes: u64 = 256 + 2 * 65_536 + 3 * 16_777_216;
    let max_distinct = short_count + (max_bytes - short_bytes) / 4;
    assert!(max_distinct < (SPARSE_FLAG as u64) - 1);
};

/// Representation of a single 64-row group inside [`MiniBlockIds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupKind {
    /// All rows in the group share a single dictionary ID.
    Constant(u32),
    /// Row IDs are bit-packed in `packed_data`.
    Packed,
    /// Majority of rows share `base_id`; lanes set in `exception_mask` store bit-packed exception
    /// IDs in `packed_data` (strictly distinct from `base_id`, indexed by `popcnt` of lower lanes).
    Sparse { base_id: u32, exception_mask: u64 },
}

/// 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, sparse base+exceptions,
/// or bit-packed).
#[derive(Debug, Clone)]
pub(crate) struct MiniBlockIds {
    bit_width: u8,
    /// Per-group constant ID (bit 31 = 0), sparse `base_id | SPARSE_FLAG` (bit 31 = 1,
    /// `!= PACKED_GROUP`), or `PACKED_GROUP` (`u32::MAX`) for dense bit-packed groups.
    group_constant: Vec<u32>,
    /// Byte offsets into `packed_data` per group (empty when all groups are constant).
    group_offsets: Vec<u32>,
    /// Exact wire payload: for each Packed group, its bit-packed lanes; for each Sparse group,
    /// its 8-byte little-endian `u64` exception mask followed immediately by its bit-packed
    /// exception IDs.
    packed_data: Vec<u8>,
}

impl MiniBlockIds {
    /// Encode dictionary IDs into 64-row mini-blocks (constant-run RLE, sparse base+exceptions,
    /// or dense bit-packed).
    ///
    /// Returns `None` if the bit-packed payload would exceed the `u32::MAX` wire length limit.
    #[must_use]
    pub(crate) fn encode(ids: &[u32], id_count: usize) -> Option<Self> {
        assert!(
            id_count < SPARSE_FLAG as usize,
            "distinct anchor count fits in 31 bits below PACKED_GROUP"
        );
        let bit_width = id_bit_width(id_count);
        let width = usize::from(bit_width);
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);

        let (plans, packed_bytes) = Self::encode_plan_groups(ids, id_count, width);
        u32::try_from(packed_bytes).ok()?;
        let has_offsets = packed_bytes > 0;
        let mut tables = GroupTablesBuilder::new(group_count, has_offsets);
        let mut packed_data = Vec::with_capacity(packed_bytes);
        for (group_index, plan) in plans.into_iter().enumerate() {
            let start = group_index * MINI_BLOCK_ROWS;
            let group_ids = &ids[start..start + group_row_count(ids.len(), group_index)];
            // Every later group starts past this offset, so an overflow here fails the
            // `packed_data.len() <= u32::MAX` check below anyway.
            let group_offset = u32::try_from(packed_data.len()).ok()?;
            match plan {
                GroupPlan::Const(first) => tables.push_constant(first),
                GroupPlan::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    tables.push_sparse(base_id, group_offset);
                    packed_data.extend_from_slice(&exception_mask.to_le_bytes());
                    pack_ids_into(
                        group_ids.iter().enumerate().filter_map(|(lane, &id)| {
                            (((exception_mask >> lane) & 1) != 0).then_some(id)
                        }),
                        width,
                        &mut packed_data,
                    );
                }
                GroupPlan::Packed => {
                    tables.push_packed(group_offset);
                    pack_ids_into(group_ids.iter().copied(), width, &mut packed_data);
                }
            }
        }
        let Ok(packed_wire_len) = u32::try_from(packed_data.len()) else {
            return None;
        };
        assert_eq!(
            packed_data.len(),
            packed_bytes,
            "emitted packed_data matches planned byte length"
        );
        assert_eq!(
            tables.constant.len(),
            group_count,
            "one table entry per 64-row group"
        );
        // Every Packed or Sparse group packs at least one id of width >= 1, so packed bytes exist
        // exactly when the offset table does (the reader requires packed groups to cover them).
        assert_eq!(
            has_offsets,
            packed_wire_len > 0,
            "packed bytes exist exactly when some group is Packed or Sparse"
        );
        Some(Self {
            bit_width,
            group_constant: tables.constant,
            group_offsets: tables.group_offsets,
            packed_data,
        })
    }

    /// Plans each 64-row group of `ids` (constant, sparse, or packed), verifies `id < id_count`
    /// in the same pass, gates each sparse group locally against its packed size, and returns the
    /// exact packed payload byte count.
    fn encode_plan_groups(ids: &[u32], id_count: usize, width: usize) -> (Vec<GroupPlan>, usize) {
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);
        let mut plans = Vec::with_capacity(group_count);
        let mut packed_bytes = 0usize;
        for group_index in 0..group_count {
            let start = group_index * MINI_BLOCK_ROWS;
            let end = start + group_row_count(ids.len(), group_index);
            let slice = &ids[start..end];
            let first = slice[0];
            let mut all_equal = true;
            let mut group_max = first;
            for &id in &slice[1..] {
                all_equal &= id == first;
                group_max = group_max.max(id);
            }
            assert!(
                (group_max as usize) < id_count,
                "every row id indexes the deduplicated anchors"
            );
            if width == 0 || all_equal {
                plans.push(GroupPlan::Const(first));
            } else if let Some((base_id, exception_mask)) = find_sparse_candidate(slice, width) {
                packed_bytes += sparse_group_wire_len(exception_mask.count_ones() as usize, width);
                plans.push(GroupPlan::Sparse {
                    base_id,
                    exception_mask,
                });
            } else {
                packed_bytes += packed_group_bytes(slice.len(), width);
                plans.push(GroupPlan::Packed);
            }
        }
        (plans, packed_bytes)
    }
}

#[inline]
const fn bit_mask(bit_width: u8) -> u32 {
    match bit_width {
        0 => 0,
        32 => u32::MAX,
        width => (1u32 << width) - 1,
    }
}

/// Unpack `count` `W`-bit IDs (`1 <= W <= 7`) from `data` (which carries `+8B` tail padding past
/// the group) into `dst`, extracting 8 byte-aligned lanes (`8 * W` bits = `W` bytes) per 64-bit
/// load.
#[inline(always)]
fn unpack_octets_u8<const W: usize>(data: &[u8], count: usize, dst: &mut [u8; MINI_BLOCK_ROWS]) {
    const {
        assert!(W >= 1 && W <= 8, "octet u8 unpack handles 1..=8 bit widths");
    }
    let mask = narrow::<u8, u32>((1u32 << W) - 1);
    let octets = count.div_ceil(8);
    let (chunks, _) = dst.as_chunks_mut::<8>();
    for (octet_idx, chunk) in chunks[..octets].iter_mut().enumerate() {
        let byte_offset = octet_idx * W;
        let word = u64::from_le_bytes(
            *data[byte_offset..]
                .first_chunk::<8>()
                .expect("packed_data carries +8B tail padding past every group"),
        );
        chunk[0] = ((word & 0xFF) as u8) & mask;
        chunk[1] = (((word >> W) & 0xFF) as u8) & mask;
        chunk[2] = (((word >> (W * 2)) & 0xFF) as u8) & mask;
        chunk[3] = (((word >> (W * 3)) & 0xFF) as u8) & mask;
        chunk[4] = (((word >> (W * 4)) & 0xFF) as u8) & mask;
        chunk[5] = (((word >> (W * 5)) & 0xFF) as u8) & mask;
        chunk[6] = (((word >> (W * 6)) & 0xFF) as u8) & mask;
        chunk[7] = (((word >> (W * 7)) & 0xFF) as u8) & mask;
    }
}

/// Unpack `out.len()` `width`-bit IDs from `data` (which carries `+8B` tail padding past the
/// group) by loading 64-bit words and extracting `LANES` IDs per load.
#[inline(always)]
fn unpack_word_lanes<const LANES: usize>(data: &[u8], width: usize, mask: u32, out: &mut [u32]) {
    let (chunks, tail) = out.as_chunks_mut::<LANES>();
    let mut bit_offset = 0usize;
    for chunk in chunks {
        let byte_offset = bit_offset >> BYTE_SHIFT;
        let shift = bit_offset & BYTE_BIT_MASK;
        let mut word = u64::from_le_bytes(
            *data[byte_offset..]
                .first_chunk::<8>()
                .expect("packed_data carries +8B tail padding past every group"),
        ) >> shift;
        for slot in chunk {
            *slot = low_u32(word) & mask;
            word >>= width;
        }
        bit_offset += width * LANES;
    }
    if !tail.is_empty() {
        let byte_offset = bit_offset >> BYTE_SHIFT;
        let shift = bit_offset & BYTE_BIT_MASK;
        let mut word = u64::from_le_bytes(
            *data[byte_offset..]
                .first_chunk::<8>()
                .expect("packed_data carries +8B tail padding past every group"),
        ) >> shift;
        for slot in tail {
            *slot = low_u32(word) & mask;
            word >>= width;
        }
    }
}

/// Minimal bit width able to address `id_count` IDs (`0` when there is at most one ID).
#[inline]
fn id_bit_width(id_count: usize) -> u8 {
    if id_count <= 1 {
        return 0;
    }
    let bit_width = usize::BITS - (id_count - 1).leading_zeros();
    assert!(
        bit_width <= 32,
        "ids are u32, so the largest id (id_count - 1) needs at most 32 bits"
    );
    assert_eq!(
        (id_count - 1) >> (bit_width - 1),
        1,
        "bit_width is minimal: the top bit of the largest id is set"
    );
    narrow(bit_width)
}

#[inline]
pub(crate) const fn packed_group_bytes(group_row_count: usize, bit_width: usize) -> usize {
    assert!(
        group_row_count <= MINI_BLOCK_ROWS,
        "a packed group or exception list holds at most one group of rows"
    );
    assert!(bit_width <= 32, "mini-block ids are at most 32 bits wide");
    if bit_width == 8 {
        group_row_count
    } else {
        (group_row_count * bit_width).div_ceil(8)
    }
}

/// Inline wire bytes for one `Sparse` group inside `packed_data`: 8-byte `u64` exception mask
/// followed immediately by `packed_group_bytes(exception_count, width)`.
#[inline]
pub(crate) const fn sparse_group_wire_len(exception_count: usize, width: usize) -> usize {
    size_of::<u64>() + packed_group_bytes(exception_count, width)
}

fn pack_ids_into(ids: impl Iterator<Item = u32>, width: usize, packed_data: &mut Vec<u8>) {
    if width == 8 {
        packed_data.extend(ids.map(narrow::<u8, u32>));
        return;
    }
    let mut bit_buffer = 0u64;
    let mut bits = 0usize;
    for id in ids {
        bit_buffer |= u64::from(id) << bits;
        bits += width;
        while bits >= 8 {
            packed_data.push((bit_buffer & 0xFF) as u8);
            bit_buffer >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        packed_data.push((bit_buffer & 0xFF) as u8);
    }
}

/// Find the dominant ID in a 64-row non-constant group using a 3-slot Misra-Gries heavy-hitter
/// summary (guaranteed to find every ID occurring strictly more than 25% of the group in O(64)
/// register ops with zero heap allocation).
#[inline]
fn find_sparse_candidate(slice: &[u32], width: usize) -> Option<(u32, u64)> {
    let group_row_count = slice.len();
    assert!(
        group_row_count <= MINI_BLOCK_ROWS,
        "the exception mask has one bit per row of a single group"
    );
    let dense_bytes = packed_group_bytes(group_row_count, width);
    if group_row_count <= 1 || sparse_group_wire_len(1, width) >= dense_bytes {
        return None;
    }

    let mut candidates = [0u32; 3];
    let mut counts = [0u8; 3];
    // Misra-Gries heavy hitters with three counters: count a tracked id, else track it in a free
    // slot, else decrement every counter.
    for &id in slice {
        let tracked = (0..3).find(|&slot| counts[slot] > 0 && candidates[slot] == id);
        if let Some(slot) = tracked {
            counts[slot] += 1;
        } else if let Some(slot) = counts.iter().position(|&count| count == 0) {
            candidates[slot] = id;
            counts[slot] = 1;
        } else {
            for count in &mut counts {
                *count -= 1;
            }
        }
    }

    let mut exact_counts = [0usize; 3];
    for &id in slice {
        for slot in 0..3 {
            if counts[slot] > 0 && id == candidates[slot] {
                exact_counts[slot] += 1;
            }
        }
    }
    let mut best_id = 0u32;
    let mut best_frequency = 0usize;
    for slot in 0..3 {
        if counts[slot] == 0 {
            continue;
        }
        let candidate = candidates[slot];
        let frequency = exact_counts[slot];
        // The most frequent id wins; a tie goes to the smaller id.
        let better = match frequency.cmp(&best_frequency) {
            Ordering::Greater => true,
            Ordering::Equal => frequency > 0 && candidate < best_id,
            Ordering::Less => false,
        };
        if better {
            best_frequency = frequency;
            best_id = candidate;
        }
    }
    if best_frequency == 0 || best_frequency >= group_row_count {
        return None;
    }
    let exception_count = group_row_count - best_frequency;
    let sparse_bytes = sparse_group_wire_len(exception_count, width);
    if sparse_bytes >= dense_bytes {
        return None;
    }
    let mut exception_mask = 0u64;
    for (lane, &id) in slice.iter().enumerate() {
        if id != best_id {
            exception_mask |= 1u64 << lane;
        }
    }
    assert_eq!(
        exception_mask.count_ones() as usize,
        exception_count,
        "every row not holding best_id is an exception lane"
    );
    Some((best_id, exception_mask))
}

enum GroupPlan {
    Const(u32),
    Packed,
    Sparse { base_id: u32, exception_mask: u64 },
}

/// Owned per-group tables of a [`MiniBlockIds`] under construction. `group_offsets` stays empty
/// unless some group is Packed or Sparse.
struct GroupTablesBuilder {
    constant: Vec<u32>,
    group_offsets: Vec<u32>,
    has_offsets: bool,
}

impl GroupTablesBuilder {
    fn new(group_count: usize, has_offsets: bool) -> Self {
        Self {
            constant: Vec::with_capacity(group_count),
            group_offsets: Vec::with_capacity(if has_offsets { group_count } else { 0 }),
            has_offsets,
        }
    }

    fn push_constant(&mut self, id: u32) {
        assert!(
            id < SPARSE_FLAG,
            "constant ID must have bit 31 clear so it does not collide with SPARSE_FLAG"
        );
        self.constant.push(id);
        if self.has_offsets {
            self.group_offsets.push(0);
        }
    }

    fn push_sparse(&mut self, base_id: u32, offset: u32) {
        assert!(self.has_offsets, "a Sparse group needs the offset table");
        assert!(
            base_id < SPARSE_FLAG - 1,
            "sparse base_id must fit in 31 bits and not collide with PACKED_GROUP"
        );
        self.constant.push(base_id | SPARSE_FLAG);
        self.group_offsets.push(offset);
    }

    fn push_packed(&mut self, offset: u32) {
        assert!(self.has_offsets, "a Packed group needs the offset table");
        self.constant.push(PACKED_GROUP);
        self.group_offsets.push(offset);
    }
}

/// Verify that a partial packed/sparse group at `group_offset` has zero trailing padding bits and
/// return its byte length in `raw_packed`.
#[inline]
fn check_packed_group_padding(
    raw_packed: &[u8],
    group_offset: usize,
    count: usize,
    width: usize,
) -> Result<usize, FrseError> {
    let bytes = packed_group_bytes(count, width);
    let trailing_bits = (count * width) & BYTE_BIT_MASK;
    if trailing_bits != 0 && (raw_packed[group_offset + bytes - 1] >> trailing_bits) != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block packed group has non-zero padding bits",
        });
    }
    Ok(bytes)
}

// ================================================================================================
// ZERO-COPY `MiniBlockIdsView<'a>` (fixed-stride indexed wire format)
// ================================================================================================

pub(crate) const INDEXED_HEADER_BYTES: usize = 4;

impl MiniBlockIds {
    /// Exact serialized byte length produced by [`Self::write_indexed_wire`].
    #[inline]
    #[must_use]
    pub(crate) fn indexed_wire_len(&self) -> usize {
        INDEXED_HEADER_BYTES
            + self.group_constant.len() * 2 * size_of::<u32>()
            + self.packed_data.len()
    }

    /// Serialize this `MiniBlockIds` array in the zero-copy fixed-stride indexed wire format:
    /// `[bit_width: u8][0, 0, 0][group_constant: u32 * G][group_offsets: u32 * G][packed_data]`.
    ///
    /// Sparse groups set bit 31 (`SPARSE_FLAG`) in `group_constant[g]` and store their 8-byte
    /// `u64` exception mask inline at `packed_data[group_offsets[g]..+8]`, followed by their
    /// bit-packed exception IDs.
    pub(crate) fn write_indexed_wire(&self, out: &mut Vec<u8>) {
        let group_count = self.group_constant.len();
        out.push(self.bit_width);
        out.extend_from_slice(&[0u8; 3]);

        for &kind_or_const in &self.group_constant {
            out.extend_from_slice(&kind_or_const.to_le_bytes());
        }
        if self.group_offsets.is_empty() {
            out.resize(out.len() + group_count * size_of::<u32>(), 0);
        } else {
            for &offset in &self.group_offsets {
                out.extend_from_slice(&offset.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.packed_data);
    }
}

/// Zero-copy borrowed view over a fixed-stride indexed `MiniBlockIds` wire section.
///
/// Opens in strict `O(1)` with zero heap allocations and requires NO `+8B` trailing padding on
/// `packed_data`: any final-group 8-byte over-read falls back to a stack-allocated `[0u8; 8]`
/// (or `[0u8; 264]`) tail buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MiniBlockIdsView<'a> {
    row_count: u32,
    bit_width: u8,
    group_kind_or_const: &'a [u8],
    group_packed_offset: &'a [u8],
    packed_data: &'a [u8],
    id_mask: u32,
}

impl<'a> MiniBlockIdsView<'a> {
    /// Open an indexed `MiniBlockIds` section in strict `O(1)` time (for trusted or CRC-verified
    /// wire buffers).
    pub(crate) fn open_trusted(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
    ) -> Result<Self, FrseError> {
        if bytes.len() < INDEXED_HEADER_BYTES {
            return Err(FrseError::Truncated {
                expected: INDEXED_HEADER_BYTES as u64,
                actual: bytes.len() as u64,
            });
        }
        let bit_width = bytes[0];
        if bytes[1] != 0 || bytes[2] != 0 || bytes[3] != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "invalid mini-block header flags",
            });
        }
        let expected_bw = id_bit_width(dict_count as usize);
        if bit_width != expected_bw {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block bit_width does not match the anchor count",
            });
        }
        let group_count = (row_count as usize).div_ceil(MINI_BLOCK_ROWS);
        let kind_len = group_count * size_of::<u32>();
        let offset_len = group_count * size_of::<u32>();
        let kind_start = INDEXED_HEADER_BYTES;
        let offset_start = kind_start + kind_len;
        let packed_start = offset_start + offset_len;
        if bytes.len() < packed_start {
            return Err(FrseError::Truncated {
                expected: packed_start as u64,
                actual: bytes.len() as u64,
            });
        }
        Ok(Self {
            row_count,
            bit_width,
            group_kind_or_const: &bytes[kind_start..offset_start],
            group_packed_offset: &bytes[offset_start..packed_start],
            packed_data: &bytes[packed_start..],
            id_mask: bit_mask(bit_width),
        })
    }

    /// Validate an untrusted indexed `MiniBlockIds` section with zero heap allocations:
    /// checks header, directory offsets, inline sparse masks, zero trailing padding bits, exact
    /// packed payload coverage, and every dictionary ID `< dict_count`.
    pub(crate) fn validate(
        bytes: &'a [u8],
        row_count: u32,
        dict_count: u32,
    ) -> Result<Self, FrseError> {
        let view = Self::open_trusted(bytes, row_count, dict_count)?;
        if row_count > 0 && dict_count == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "non-empty mini-block cannot reference empty dictionary",
            });
        }
        let width = usize::from(view.bit_width);
        let ids_fill_width = width > 0 && (1u64 << width) == u64::from(dict_count);
        let mut expected_offset = 0usize;
        let mut buf = [0u32; MINI_BLOCK_ROWS];

        for group_index in 0..view.group_count() {
            let kind_or_const = read_le_u32(view.group_kind_or_const, group_index);
            let offset = read_le_u32(view.group_packed_offset, group_index) as usize;
            let count = group_row_count(row_count as usize, group_index);

            if kind_or_const == PACKED_GROUP {
                expected_offset = view.validate_packed_group(
                    count,
                    offset,
                    expected_offset,
                    dict_count,
                    ids_fill_width,
                    &mut buf,
                )?;
            } else if (kind_or_const & SPARSE_FLAG) != 0 {
                let base_id = kind_or_const & !SPARSE_FLAG;
                expected_offset = view.validate_sparse_group(
                    count,
                    base_id,
                    offset,
                    expected_offset,
                    dict_count,
                    ids_fill_width,
                    &mut buf,
                )?;
            } else {
                if kind_or_const >= dict_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block constant ID out of anchor bounds",
                    });
                }
                if offset != 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block constant group must have zero packed offset",
                    });
                }
            }
        }
        if expected_offset != view.packed_data.len() {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed groups do not cover the packed payload",
            });
        }
        Ok(view)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing validation loop state"
    )]
    fn validate_packed_group(
        &self,
        count: usize,
        offset: usize,
        expected_offset: usize,
        dict_count: u32,
        ids_fill_width: bool,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) -> Result<usize, FrseError> {
        let width = usize::from(self.bit_width);
        if width == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block cannot contain packed groups",
            });
        }
        if offset != expected_offset {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed group offset mismatch",
            });
        }
        let end = self.check_packed_span(expected_offset, count, width)?;
        if !ids_fill_width {
            self.unpack_packed_lanes_at(expected_offset, count, buf);
            if buf[..count].iter().any(|&id| id >= dict_count) {
                return Err(FrseError::CorruptBlock {
                    detail: "mini-block packed ID out of anchor bounds",
                });
            }
        }
        Ok(end)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing validation loop state"
    )]
    fn validate_sparse_group(
        &self,
        count: usize,
        base_id: u32,
        offset: usize,
        expected_offset: usize,
        dict_count: u32,
        ids_fill_width: bool,
        buf: &mut [u32; MINI_BLOCK_ROWS],
    ) -> Result<usize, FrseError> {
        let width = usize::from(self.bit_width);
        if width == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "width-0 mini-block cannot contain sparse groups",
            });
        }
        if base_id >= dict_count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse base ID out of anchor bounds",
            });
        }
        if offset != expected_offset {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse group offset mismatch",
            });
        }
        let Some(exc_start) = offset.checked_add(size_of::<u64>()) else {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse mask offset overflow",
            });
        };
        if exc_start > self.packed_data.len() {
            return Err(FrseError::Truncated {
                expected: exc_start as u64,
                actual: self.packed_data.len() as u64,
            });
        }
        let sparse_mask = u64::from_le_bytes(
            *self.packed_data[offset..]
                .first_chunk::<8>()
                .expect("checked offset + 8 <= packed_data.len()"),
        );
        if sparse_mask == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse group has empty exception mask",
            });
        }
        if (sparse_mask & !word_tail_mask(count)) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse mask sets bit past group length",
            });
        }
        let exception_count = sparse_mask.count_ones() as usize;
        if exception_count >= count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse group has no base lanes",
            });
        }
        let end = self.check_packed_span(exc_start, exception_count, width)?;
        self.unpack_packed_lanes_at(exc_start, exception_count, buf);
        for &id in &buf[..exception_count] {
            if !ids_fill_width && id >= dict_count {
                return Err(FrseError::CorruptBlock {
                    detail: "mini-block sparse exception ID out of anchor bounds",
                });
            }
            if id == base_id {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical mini-block sparse exception equals base_id",
                });
            }
        }
        Ok(end)
    }

    fn check_packed_span(
        &self,
        offset: usize,
        count: usize,
        width: usize,
    ) -> Result<usize, FrseError> {
        let group_bytes = packed_group_bytes(count, width);
        let Some(end) = offset.checked_add(group_bytes) else {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed offset overflow",
            });
        };
        if end > self.packed_data.len() {
            return Err(FrseError::Truncated {
                expected: end as u64,
                actual: self.packed_data.len() as u64,
            });
        }
        check_packed_group_padding(self.packed_data, offset, count, width)?;
        Ok(end)
    }

    #[cfg(test)]
    #[inline(always)]
    #[must_use]
    pub(crate) const fn row_count(&self) -> u32 {
        self.row_count
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn group_count(&self) -> usize {
        (self.row_count as usize).div_ceil(MINI_BLOCK_ROWS)
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn group_kind(&self, group_index: usize) -> GroupKind {
        let kind_or_const = read_le_u32(self.group_kind_or_const, group_index);
        if kind_or_const == PACKED_GROUP {
            GroupKind::Packed
        } else if (kind_or_const & SPARSE_FLAG) != 0 {
            let base_id = kind_or_const & !SPARSE_FLAG;
            let offset = self.group_offset(group_index);
            let exception_mask = u64::from_le_bytes(
                *self.packed_data[offset..]
                    .first_chunk::<8>()
                    .expect("validated sparse group starts with 8-byte exception mask"),
            );
            GroupKind::Sparse {
                base_id,
                exception_mask,
            }
        } else {
            GroupKind::Constant(kind_or_const)
        }
    }

    #[inline(always)]
    fn group_offset(&self, group_index: usize) -> usize {
        read_le_u32(self.group_packed_offset, group_index) as usize
    }

    /// Load a single packed lane starting at byte offset `data_start` inside `packed_data`, with
    /// safe stack-tail handling when within 8 bytes of the end of `packed_data`.
    #[inline(always)]
    fn read_packed_lane_at(&self, data_start: usize, packed_lane: usize) -> u32 {
        let width = usize::from(self.bit_width);
        if width == 8 {
            return u32::from(self.packed_data[data_start + packed_lane]);
        }
        let bit_offset = packed_lane * width;
        let byte_pos = data_start + (bit_offset >> BYTE_SHIFT);
        let shift = bit_offset & BYTE_BIT_MASK;
        let word = load_u64_le_tail_safe(self.packed_data, byte_pos);
        low_u32(word >> shift) & self.id_mask
    }

    /// Load the 64-lane 1-bit packed word for `group_index` (`bit_width() == 1`) with safe
    /// stack-tail handling.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn packed_u1_word(&self, group_index: usize) -> u64 {
        assert_eq!(self.bit_width, 1, "packed_u1_word requires bit_width == 1");
        load_u64_le_tail_safe(self.packed_data, self.group_offset(group_index))
    }

    /// Look up the dictionary ID for `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub(crate) fn id_at(&self, row_id: usize) -> u32 {
        assert!(row_id < self.row_count as usize, "row_id out of bounds");
        let group_index = row_id >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_id & MINI_BLOCK_ROW_MASK;
        match self.group_kind(group_index) {
            GroupKind::Constant(constant_id) => constant_id,
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let lane_bit = 1u64 << lane;
                if (exception_mask & lane_bit) == 0 {
                    base_id
                } else {
                    let packed_lane = (exception_mask & (lane_bit - 1)).count_ones() as usize;
                    let exc_start = self.group_offset(group_index) + size_of::<u64>();
                    self.read_packed_lane_at(exc_start, packed_lane)
                }
            }
            GroupKind::Packed => self.read_packed_lane_at(self.group_offset(group_index), lane),
        }
    }

    /// Unpack `count` bit-packed values starting at `group_start` into `dst[..count]` for
    /// compile-time `WIDTH` in `1..=8`, using a stack tail buffer on the final group when
    /// `packed_data` has no trailing `+8B` padding.
    #[inline(always)]
    fn unpack_packed_u8_const<const WIDTH: usize>(
        &self,
        group_start: usize,
        count: usize,
        dst: &mut [u8; MINI_BLOCK_ROWS],
    ) {
        const {
            assert!(
                WIDTH >= 1 && WIDTH <= 8,
                "unpack_packed_u8_const requires bit width in 1..=8"
            );
        }
        if count == 0 {
            return;
        }
        let group_bytes = packed_group_bytes(count, WIDTH);
        match WIDTH {
            8 => dst[..count].copy_from_slice(&self.packed_data[group_start..group_start + count]),
            1 => {
                let src = &self.packed_data[group_start..group_start + group_bytes];
                let (octets, _) = dst.as_chunks_mut::<8>();
                for (octet, &byte) in octets.iter_mut().zip(src) {
                    octet[0] = byte & 1;
                    octet[1] = (byte >> 1) & 1;
                    octet[2] = (byte >> 2) & 1;
                    octet[3] = (byte >> 3) & 1;
                    octet[4] = (byte >> 4) & 1;
                    octet[5] = (byte >> 5) & 1;
                    octet[6] = (byte >> 6) & 1;
                    octet[7] = byte >> 7;
                }
            }
            2 => {
                let src = &self.packed_data[group_start..group_start + group_bytes];
                let (quads, _) = dst.as_chunks_mut::<4>();
                for (quad, &byte) in quads.iter_mut().zip(src) {
                    quad[0] = byte & 0x03;
                    quad[1] = (byte >> 2) & 0x03;
                    quad[2] = (byte >> 4) & 0x03;
                    quad[3] = byte >> 6;
                }
            }
            4 => {
                let src = &self.packed_data[group_start..group_start + group_bytes];
                let (pairs, _) = dst.as_chunks_mut::<2>();
                for (pair, &byte) in pairs.iter_mut().zip(src) {
                    pair[0] = byte & 0x0F;
                    pair[1] = byte >> 4;
                }
            }
            _ => {
                if group_start + group_bytes + 8 <= self.packed_data.len() {
                    let data = &self.packed_data[group_start..group_start + group_bytes + 8];
                    unpack_octets_u8::<WIDTH>(data, count, dst);
                } else {
                    let mut padded = [0u8; MINI_BLOCK_ROWS + 8];
                    padded[..group_bytes]
                        .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
                    unpack_octets_u8::<WIDTH>(&padded[..group_bytes + 8], count, dst);
                }
            }
        }
    }

    /// Unpack `count` bit-packed lanes starting at byte offset `group_start` into `out[..count]`
    /// with safe stack-tail handling.
    #[inline]
    fn unpack_packed_lanes_at(
        &self,
        group_start: usize,
        count: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        if count == 0 {
            return;
        }
        match self.bit_width {
            0 => {
                out[..count].fill(0);
                return;
            }
            8 => {
                for (dst, &byte) in out[..count]
                    .iter_mut()
                    .zip(&self.packed_data[group_start..group_start + count])
                {
                    *dst = u32::from(byte);
                }
                return;
            }
            bw @ 1..=7 => {
                let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
                if bw == 1 {
                    self.unpack_packed_u8_const::<1>(group_start, count, &mut u8_buf);
                } else {
                    dispatch_u8_width!(bw, WIDTH => {
                        self.unpack_packed_u8_const::<WIDTH>(group_start, count, &mut u8_buf);
                    });
                }
                for (dst, &byte) in out[..count].iter_mut().zip(&u8_buf[..count]) {
                    *dst = u32::from(byte);
                }
                return;
            }
            16 => {
                let bytes = &self.packed_data[group_start..group_start + count * 2];
                let (chunks, _) = bytes.as_chunks::<2>();
                for (dst, &chunk) in out.iter_mut().zip(chunks) {
                    *dst = u32::from(u16::from_le_bytes(chunk));
                }
                return;
            }
            _ => {}
        }
        let width = usize::from(self.bit_width);
        let group_bytes = packed_group_bytes(count, width);
        let mask = self.id_mask;
        let target = &mut out[..count];
        if group_start + group_bytes + 8 <= self.packed_data.len() {
            let data = &self.packed_data[group_start..group_start + group_bytes + 8];
            unpack_wide_slice(data, width, mask, target);
        } else {
            let mut padded = [0u8; MINI_BLOCK_ROWS * 4 + 8];
            padded[..group_bytes]
                .copy_from_slice(&self.packed_data[group_start..group_start + group_bytes]);
            unpack_wide_slice(&padded[..group_bytes + 8], width, mask, target);
        }
    }

    /// Materialize all dictionary IDs of 64-row group `group_index` (`Constant`, `Packed`, or
    /// `Sparse`) into `out[..count]` and return `count` (`1..=64`).
    #[inline]
    pub(crate) fn unpack_group(
        &self,
        group_index: usize,
        out: &mut [u32; MINI_BLOCK_ROWS],
    ) -> usize {
        let count = group_row_count(self.row_count as usize, group_index);
        match self.group_kind(group_index) {
            GroupKind::Constant(constant_id) => out[..count].fill(constant_id),
            GroupKind::Packed => {
                self.unpack_packed_lanes_at(self.group_offset(group_index), count, out);
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let mut exc_buf = [0u32; MINI_BLOCK_ROWS];
                let exc_count = exception_mask.count_ones() as usize;
                let exc_start = self.group_offset(group_index) + size_of::<u64>();
                self.unpack_packed_lanes_at(exc_start, exc_count, &mut exc_buf);
                out[..count].fill(base_id);
                let mut mask = exception_mask;
                let mut exc_idx = 0usize;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    out[lane] = exc_buf[exc_idx];
                    exc_idx += 1;
                    mask &= mask - 1;
                }
            }
        }
        count
    }

    /// Unpack dictionary IDs for `range` (`range.end <= self.row_count()`) into
    /// `out[..range.len()]`.
    pub(crate) fn unpack_range(&self, range: Range<usize>, out: &mut [u32]) {
        assert!(
            range.start <= range.end && range.end <= self.row_count as usize,
            "unpack_range out of bounds"
        );
        assert!(
            out.len() >= range.len(),
            "unpack_range output buffer too small"
        );
        let mut row = range.start;
        let mut out_pos = 0usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < range.end {
            let group_index = row >> MINI_BLOCK_ROW_SHIFT;
            let lane = row & MINI_BLOCK_ROW_MASK;
            let group_len = self.unpack_group(group_index, &mut group_buf);
            let take = (group_len - lane).min(range.end - row);
            out[out_pos..out_pos + take].copy_from_slice(&group_buf[lane..lane + take]);
            row += take;
            out_pos += take;
        }
    }

    /// Evaluate `id == target_id` across all active rows, writing 64-bit mask words into
    /// `out_bitmap[..self.group_count()]`.
    pub(crate) fn filter_id_eq(
        &self,
        target_id: u32,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        self.filter_groups(active_rows, out_bitmap, true, |id| id == target_id);
    }

    /// Evaluate `id_range.contains(&id)` across all active rows, writing 64-bit mask words into
    /// `out_bitmap[..self.group_count()]`.
    pub(crate) fn filter_id_range(
        &self,
        id_range: Range<u32>,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        self.filter_groups(active_rows, out_bitmap, false, |id| {
            id >= id_range.start && id < id_range.end
        });
    }

    /// Broadcast a dictionary-ID hit bitset (`hit_bits`) across all active rows, writing 64-bit
    /// mask words into `out_bitmap[..self.group_count()]`.
    pub(crate) fn filter_hit_set(
        &self,
        hit_bits: &[u64],
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
    ) {
        self.filter_groups(active_rows, out_bitmap, false, |id| {
            let word_idx = (id as usize) >> 6;
            word_idx < hit_bits.len() && ((hit_bits[word_idx] >> (id & 63)) & 1) != 0
        });
    }

    fn filter_groups(
        &self,
        active_rows: ActiveRows<'_>,
        out_bitmap: &mut [u64],
        base_match_excludes_exceptions: bool,
        pred: impl Fn(u32) -> bool,
    ) {
        let group_count = self.group_count();
        let row_count = self.row_count as usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        for (group_index, out_word) in out_bitmap.iter_mut().enumerate().take(group_count) {
            let count = group_row_count(row_count, group_index);
            let active_bits = if active_rows.is_masked() {
                active_rows.word(group_index)
            } else {
                word_tail_mask(count)
            };
            if active_bits == 0 {
                *out_word = 0;
                continue;
            }
            *out_word = match self.group_kind(group_index) {
                GroupKind::Constant(constant_id) => {
                    if pred(constant_id) {
                        active_bits
                    } else {
                        0
                    }
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    let base_matches = pred(base_id);
                    if base_matches && base_match_excludes_exceptions {
                        active_bits & !exception_mask
                    } else {
                        let mut bits = if base_matches { !exception_mask } else { 0 };
                        if (active_bits & exception_mask) != 0 {
                            let exc_count = exception_mask.count_ones() as usize;
                            let exc_start = self.group_offset(group_index) + size_of::<u64>();
                            self.unpack_packed_lanes_at(exc_start, exc_count, &mut group_buf);
                            let mut mask = exception_mask;
                            let mut exc_idx = 0usize;
                            while mask != 0 {
                                let lane = mask.trailing_zeros() as usize;
                                if pred(group_buf[exc_idx]) {
                                    bits |= 1u64 << lane;
                                }
                                exc_idx += 1;
                                mask &= mask - 1;
                            }
                        }
                        bits & active_bits
                    }
                }
                GroupKind::Packed => {
                    self.unpack_packed_lanes_at(
                        self.group_offset(group_index),
                        count,
                        &mut group_buf,
                    );
                    let mut bits = 0u64;
                    for (lane, &id) in group_buf[..count].iter().enumerate() {
                        if pred(id) {
                            bits |= 1u64 << lane;
                        }
                    }
                    bits & active_bits
                }
            };
        }
    }
}

#[inline(always)]
fn read_le_u32(slice: &[u8], index: usize) -> u32 {
    let off = index * 4;
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

#[inline(always)]
fn load_u64_le_tail_safe(data: &[u8], byte_pos: usize) -> u64 {
    if let Some(chunk) = data[byte_pos..].first_chunk::<8>() {
        u64::from_le_bytes(*chunk)
    } else {
        let mut tail = [0u8; 8];
        let avail = data.len() - byte_pos;
        tail[..avail].copy_from_slice(&data[byte_pos..]);
        u64::from_le_bytes(tail)
    }
}

#[inline(always)]
fn unpack_wide_slice(data: &[u8], width: usize, mask: u32, target: &mut [u32]) {
    if width <= 12 {
        unpack_word_lanes::<4>(data, width, mask, target);
    } else if width <= 16 {
        unpack_word_lanes::<3>(data, width, mask, target);
    } else if width <= 28 {
        unpack_word_lanes::<2>(data, width, mask, target);
    } else {
        unpack_word_lanes::<1>(data, width, mask, target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_indexed_view_filters(view: MiniBlockIdsView<'_>, ids: &[u32], dict_count: usize) {
        if ids.is_empty() {
            return;
        }
        let g = view.group_count();
        let active = ActiveRows::new(None, None, view.row_count()).expect("active");
        let mut bitmap = vec![u64::MAX; g];

        let target = ids[ids.len() - 1];
        view.filter_id_eq(target, active, &mut bitmap);
        for (r, &id) in ids.iter().enumerate() {
            let bit = ((bitmap[r >> 6] >> (r & 63)) & 1) != 0;
            assert_eq!(bit, id == target, "filter_id_eq row={r}");
        }

        let lo = ids[0].min(target);
        let hi = ids[0].max(target).saturating_add(1);
        view.filter_id_range(lo..hi, active, &mut bitmap);
        for (r, &id) in ids.iter().enumerate() {
            let bit = ((bitmap[r >> 6] >> (r & 63)) & 1) != 0;
            assert_eq!(bit, id >= lo && id < hi, "filter_id_range row={r}");
        }

        let mut hit_bits = vec![0u64; dict_count.div_ceil(64)];
        for &v in &[ids[0], target] {
            hit_bits[(v as usize) >> 6] |= 1u64 << (v & 63);
        }
        view.filter_hit_set(&hit_bits, active, &mut bitmap);
        for (r, &id) in ids.iter().enumerate() {
            let bit = ((bitmap[r >> 6] >> (r & 63)) & 1) != 0;
            assert_eq!(bit, id == ids[0] || id == target, "filter_hit_set row={r}");
        }
    }

    fn verify_indexed_view_roundtrip(ids: &[u32], dict_count: usize) {
        let mini = MiniBlockIds::encode(ids, dict_count).expect("encode");
        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);

        let g = ids.len().div_ceil(MINI_BLOCK_ROWS);
        let expected_len = INDEXED_HEADER_BYTES + g * 8 + mini.packed_data.len();
        assert_eq!(wire.len(), expected_len, "no +8B padding on wire");

        let row_count = narrow(ids.len());
        let dict_u32 = narrow(dict_count);
        let validated = MiniBlockIdsView::validate(&wire, row_count, dict_u32).expect("validate");
        let trusted =
            MiniBlockIdsView::open_trusted(&wire, row_count, dict_u32).expect("open_trusted");

        for view in [validated, trusted] {
            assert_eq!(view.row_count(), row_count);
            assert_eq!(view.bit_width(), mini.bit_width);
            assert_eq!(view.group_count(), g);

            for (r, &expected) in ids.iter().enumerate() {
                assert_eq!(view.id_at(r), expected, "id_at({r})");
            }

            let mut buf = [0u32; MINI_BLOCK_ROWS];
            for (group_idx, chunk) in ids.chunks(MINI_BLOCK_ROWS).enumerate() {
                let len = view.unpack_group(group_idx, &mut buf);
                assert_eq!(&buf[..len], chunk);
                if view.bit_width() == 1 && matches!(view.group_kind(group_idx), GroupKind::Packed)
                {
                    let word = view.packed_u1_word(group_idx);
                    for (lane, &expected) in chunk.iter().enumerate() {
                        assert_eq!(((word >> lane) & 1) as u32, expected);
                    }
                }
            }

            if ids.len() >= 10 {
                let start = 3;
                let end = ids.len() - 2;
                let mut range_out = vec![0u32; end - start];
                view.unpack_range(start..end, &mut range_out);
                assert_eq!(range_out, &ids[start..end]);
            }

            verify_indexed_view_filters(view, ids, dict_count);
        }
    }

    #[test]
    fn indexed_view_roundtrip_constant_packed_sparse_and_tail_safety() {
        verify_indexed_view_roundtrip(&[], 0);
        verify_indexed_view_roundtrip(&vec![0u32; 130], 1);
        verify_indexed_view_roundtrip(&vec![5u32; 130], 10);

        for dict_count in [
            2usize, 4, 7, 16, 25, 60, 100, 256, 300, 4096, 5000, 65536, 70000,
        ] {
            let last_id: u32 = narrow(dict_count - 1);
            for tail in [1usize, 3, 7, 63, 64] {
                let total = MINI_BLOCK_ROWS * 3 + tail;
                let mut ids = Vec::with_capacity(total);
                ids.extend(std::iter::repeat_n(1u32.min(last_id), MINI_BLOCK_ROWS));
                for lane in 0..MINI_BLOCK_ROWS {
                    ids.push(if lane == 5 || lane == 58 { last_id } else { 0 });
                }
                for lane in 0..MINI_BLOCK_ROWS {
                    ids.push(narrow((lane * 37 + 3) % dict_count));
                }
                for lane in 0..tail {
                    ids.push(narrow((lane * 19 + 1) % dict_count));
                }
                verify_indexed_view_roundtrip(&ids, dict_count);
            }
        }
    }

    #[test]
    fn indexed_view_untrusted_rejects_corrupt_inputs() {
        let mut ids = vec![0u32; 195];
        ids[..64].fill(7);
        ids[64 + 3] = 299;
        ids[64 + 40] = 150;
        for (i, slot) in ids.iter_mut().enumerate().take(192).skip(128) {
            *slot = narrow((i * 13) % 300);
        }
        ids[192] = 10;
        ids[193] = 20;
        ids[194] = 30;

        let mini = MiniBlockIds::encode(&ids, 300).expect("encode");
        assert!(
            (mini.group_constant[1] & SPARSE_FLAG) != 0,
            "group 1 must be Sparse with SPARSE_FLAG set"
        );
        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);

        // 1. Truncated header.
        assert!(matches!(
            MiniBlockIdsView::validate(&wire[..3], 195, 300),
            Err(FrseError::Truncated { .. })
        ));

        // 2. Non-zero reserved byte (byte 1 or byte 2).
        for byte_idx in [1usize, 2, 3] {
            let mut bad_res = wire.clone();
            bad_res[byte_idx] = 1;
            assert!(matches!(
                MiniBlockIdsView::validate(&bad_res, 195, 300),
                Err(FrseError::CorruptBlock { .. })
            ));
        }

        // 3. Bit width mismatch.
        let mut bad_bw = wire.clone();
        bad_bw[0] = 8;
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_bw, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 4. OOB constant ID on group 0.
        let mut bad_const = wire.clone();
        bad_const[4..8].copy_from_slice(&300u32.to_le_bytes());
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_const, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 5. Non-zero packed offset on constant group 0.
        let mut bad_const_off = wire.clone();
        let off_start = 4 + 4 * 4;
        bad_const_off[off_start..off_start + 4].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_const_off, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn indexed_view_untrusted_rejects_corrupt_sparse_and_padding() {
        let mut ids = vec![0u32; 195];
        ids[..64].fill(7);
        ids[64 + 3] = 299;
        ids[64 + 40] = 150;
        for (i, slot) in ids.iter_mut().enumerate().take(192).skip(128) {
            *slot = narrow((i * 13) % 300);
        }
        ids[192] = 10;
        ids[193] = 20;
        ids[194] = 30;
        let mini = MiniBlockIds::encode(&ids, 300).expect("encode");
        let mut wire = Vec::new();
        mini.write_indexed_wire(&mut wire);
        let packed_start = 4 + 4 * 8;

        // 6. Sparse group 1 with zero inline exception mask.
        let mut bad_zero_mask = wire.clone();
        bad_zero_mask[packed_start..packed_start + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_zero_mask, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 7. Sparse group truncated inside its inline 8-byte mask.
        assert!(matches!(
            MiniBlockIdsView::validate(&wire[..packed_start + 4], 195, 300),
            Err(FrseError::Truncated { .. })
        ));

        // 8. Trailing byte in packed_data.
        let mut trailing = wire.clone();
        trailing.push(0);
        assert!(matches!(
            MiniBlockIdsView::validate(&trailing, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 9. Non-zero trailing padding bits on partial last group (3 * 9 = 27 bits -> 5 pad bits).
        let mut bad_pad = wire.clone();
        *bad_pad.last_mut().expect("non-empty") |= 0x80;
        assert!(matches!(
            MiniBlockIdsView::validate(&bad_pad, 195, 300),
            Err(FrseError::CorruptBlock { .. })
        ));
    }
}
