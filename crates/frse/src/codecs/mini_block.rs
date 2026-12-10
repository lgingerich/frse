//! 64-row O(1) mini-block array storing dictionary IDs (constant-run RLE, sparse base+exceptions,
//! or bit-packed).

use std::cmp::Ordering;

use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_BITS, BYTE_BIT_MASK, BYTE_SHIFT};
use crate::util::wire::{WireReader, WireSink};
use crate::util::{low_u32, narrow, shrink_if_oversized};

/// Number of rows per [`MiniBlockIds`] group (`2^MINI_BLOCK_ROW_SHIFT == 64`).
///
/// Matches [`BITMAP_WORD_BITS`] (`64`) so whole-dictionary filters, hashes, and zone maps
/// process one mini-block group per `u64` bitmap word.
pub(crate) const MINI_BLOCK_ROWS: usize = 64;
/// Base-2 logarithm of [`MINI_BLOCK_ROWS`] (`row_id >> MINI_BLOCK_ROW_SHIFT` gives `group_index`).
pub(crate) const MINI_BLOCK_ROW_SHIFT: usize = 6;
/// Bitmask for a row's lane inside its [`MINI_BLOCK_ROWS`]-row group (`MINI_BLOCK_ROWS - 1`).
pub(crate) const MINI_BLOCK_ROW_MASK: usize = MINI_BLOCK_ROWS - 1;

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

pub(crate) use dispatch_u8_width;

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

/// High bit of the wire `bit_width` byte signaling the 3-kind (2 bits/group) layout that permits
/// [`GroupKind::Sparse`] groups. When clear (`0`), the classic 1-bit/group layout is used with
/// zero overhead on dense blocks.
const SPARSE_MODE_FLAG: u8 = 0x80;
/// Bit 6 of the wire `bit_width` byte signaling the run-length encoded group stream (mutually
/// exclusive with [`SPARSE_MODE_FLAG`]), which encodes runs of identical `Constant(id)`, `Packed`,
/// and `Sparse` groups in a single compact stream whenever strictly smaller than the flat layout.
const RLE_GROUPS_FLAG: u8 = 0x40;
const GROUP_KIND_PACKED: u8 = 0;
const GROUP_KIND_CONSTANT: u8 = 1;
const GROUP_KIND_SPARSE: u8 = 2;

const RLE_TAG_CONSTANT: u8 = 0;
const RLE_TAG_PACKED: u8 = 1;
const RLE_TAG_SPARSE: u8 = 2;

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
    /// Per-group constant ID, sparse `base_id` (when `group_sparse_mask[group_index] != 0`), or
    /// `PACKED_GROUP` (`u32::MAX`) for dense bit-packed groups.
    group_constant: Vec<u32>,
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

impl MiniBlockIds {
    /// Encode dictionary IDs into 64-row mini-blocks (constant-run RLE, sparse base+exceptions,
    /// or dense bit-packed).
    ///
    /// Returns `None` if the bit-packed payload would exceed the `u32::MAX` wire length limit.
    #[must_use]
    pub(crate) fn encode(ids: &[u32], id_count: usize) -> Option<Self> {
        let bit_width = id_bit_width(id_count);
        let width = usize::from(bit_width);
        let id_bytes = id_byte_width(width);
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);

        let (plans, use_sparse, packed_bytes) =
            Self::encode_plan_groups(ids, id_count, width, id_bytes);
        let has_offsets = packed_bytes > 0;
        let mut tables = GroupTablesBuilder::new(group_count, use_sparse, has_offsets);
        let mut packed_data = Vec::with_capacity(if packed_bytes > 0 {
            packed_bytes + 8
        } else {
            0
        });
        for (group_index, plan) in plans.into_iter().enumerate() {
            let start = group_index * MINI_BLOCK_ROWS;
            let group_ids = &ids[start..start + group_row_count(ids.len(), group_index)];
            // Every later group starts past this offset, so an overflow here fails the
            // `packed_wire_len` check below anyway.
            let group_offset = u32::try_from(packed_data.len()).ok()?;
            match plan {
                GroupPlan::Const(first) => tables.push_constant(first),
                GroupPlan::Sparse {
                    base_id,
                    exception_mask,
                } if use_sparse => {
                    tables.push_sparse(base_id, exception_mask, group_offset);
                    pack_ids_into(
                        group_ids.iter().enumerate().filter_map(|(lane, &id)| {
                            (((exception_mask >> lane) & 1) != 0).then_some(id)
                        }),
                        width,
                        &mut packed_data,
                    );
                }
                GroupPlan::Packed | GroupPlan::Sparse { .. } => {
                    tables.push_packed(group_offset);
                    pack_ids_into(group_ids.iter().copied(), width, &mut packed_data);
                }
            }
        }
        let Ok(packed_wire_len) = u32::try_from(packed_data.len()) else {
            return None;
        };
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
        if packed_wire_len > 0 {
            packed_data.resize(packed_wire_len as usize + 8, 0);
            shrink_if_oversized(&mut packed_data);
        }
        Some(Self {
            bit_width,
            group_constant: tables.constant,
            group_sparse_mask: tables.sparse_mask,
            group_offsets: tables.group_offsets,
            packed_data,
            packed_wire_len,
            id_mask: bit_mask(bit_width),
        })
    }

    /// Plans each 64-row group of `ids` (constant, sparse, or packed), verifies `id < id_count`
    /// in the same pass, decides whether the sparse kind table pays for itself, and returns the
    /// exact packed payload byte count.
    fn encode_plan_groups(
        ids: &[u32],
        id_count: usize,
        width: usize,
        id_bytes: usize,
    ) -> (Vec<GroupPlan>, bool, usize) {
        let group_count = ids.len().div_ceil(MINI_BLOCK_ROWS);
        let mut plans = Vec::with_capacity(group_count);
        let mut sparse_group_count = 0usize;
        let mut total_sparse_savings = 0usize;
        let mut packed_bytes_dense = 0usize;
        let mut packed_bytes_sparse = 0usize;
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
            } else if let Some((base_id, exception_mask, saving)) =
                find_sparse_candidate(slice, width, id_bytes)
            {
                sparse_group_count += 1;
                total_sparse_savings += saving;
                packed_bytes_dense += packed_group_bytes(slice.len(), width);
                packed_bytes_sparse +=
                    packed_group_bytes(exception_mask.count_ones() as usize, width);
                plans.push(GroupPlan::Sparse {
                    base_id,
                    exception_mask,
                });
            } else {
                let bytes = packed_group_bytes(slice.len(), width);
                packed_bytes_dense += bytes;
                packed_bytes_sparse += bytes;
                plans.push(GroupPlan::Packed);
            }
        }
        let use_sparse =
            sparse_group_count > 0 && total_sparse_savings > extra_kind_table_bytes(group_count);
        let packed_bytes = if use_sparse {
            packed_bytes_sparse
        } else {
            packed_bytes_dense
        };
        (plans, use_sparse, packed_bytes)
    }

    #[inline(always)]
    pub(crate) const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    #[inline(always)]
    pub(crate) fn group_count(&self) -> usize {
        self.group_constant.len()
    }

    #[inline(always)]
    pub(crate) fn group_kind(&self, group_index: usize) -> GroupKind {
        let constant_id = self.group_constant[group_index];
        if constant_id == PACKED_GROUP {
            GroupKind::Packed
        } else if !self.group_sparse_mask.is_empty() {
            let exception_mask = self.group_sparse_mask[group_index];
            if exception_mask != 0 {
                GroupKind::Sparse {
                    base_id: constant_id,
                    exception_mask,
                }
            } else {
                GroupKind::Constant(constant_id)
            }
        } else {
            GroupKind::Constant(constant_id)
        }
    }

    /// Borrow the raw packed bytes for an 8-bit group `group_index` of length `count`.
    #[inline(always)]
    pub(crate) fn packed_u8_group(&self, group_index: usize, group_row_count: usize) -> &[u8] {
        let group_start = self.group_offsets[group_index] as usize;
        &self.packed_data[group_start..group_start + group_row_count]
    }

    /// Load the 64-lane 1-bit packed word for `group_index` (`bit_width() == 1`).
    ///
    /// For partial trailing groups (`count < 64`), bits at or above `count` are zero-padded and
    /// callers mask against `active_bits`.
    #[inline(always)]
    pub(crate) fn packed_u1_word(&self, group_index: usize) -> u64 {
        assert_eq!(self.bit_width, 1, "packed_u1_word requires bit_width == 1");
        let group_start = self.group_offsets[group_index] as usize;
        u64::from_le_bytes(
            *self.packed_data[group_start..]
                .first_chunk::<8>()
                .expect("packed_data carries +8B tail padding past every group"),
        )
    }

    /// Unpack `count` bit-packed values from `group_index` into `dst` for a compile-time
    /// `WIDTH` in `1..=8` (zero heap allocation).
    ///
    /// At least `dst[..count]` are populated with the decoded IDs; lanes in `count..64` may be
    /// overwritten with trailing unpacked/zero bytes and must be ignored or masked by the caller.
    #[inline(always)]
    pub(crate) fn unpack_group_u8_const<const WIDTH: usize>(
        &self,
        group_index: usize,
        count: usize,
        dst: &mut [u8; MINI_BLOCK_ROWS],
    ) {
        const {
            assert!(
                WIDTH >= 1 && WIDTH <= 8,
                "unpack_group_u8_const requires bit width in 1..=8"
            );
        }
        assert_eq!(
            usize::from(self.bit_width),
            WIDTH,
            "unpack_group_u8_const WIDTH must match MiniBlockIds::bit_width"
        );
        if count == 0 {
            return;
        }
        let group_start = self.group_offsets[group_index] as usize;
        let group_bytes = packed_group_bytes(count, WIDTH);
        if WIDTH == 8 {
            dst[..count].copy_from_slice(&self.packed_data[group_start..group_start + count]);
        } else if WIDTH == 1 {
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
        } else if WIDTH == 2 {
            let src = &self.packed_data[group_start..group_start + group_bytes];
            let (quads, _) = dst.as_chunks_mut::<4>();
            for (quad, &byte) in quads.iter_mut().zip(src) {
                quad[0] = byte & 0x03;
                quad[1] = (byte >> 2) & 0x03;
                quad[2] = (byte >> 4) & 0x03;
                quad[3] = byte >> 6;
            }
        } else if WIDTH == 4 {
            let src = &self.packed_data[group_start..group_start + group_bytes];
            let (pairs, _) = dst.as_chunks_mut::<2>();
            for (pair, &byte) in pairs.iter_mut().zip(src) {
                pair[0] = byte & 0x0F;
                pair[1] = byte >> 4;
            }
        } else {
            let data = &self.packed_data[group_start..group_start + group_bytes + 8];
            unpack_octets_u8::<WIDTH>(data, count, dst);
        }
    }

    /// Unpack `count` bit-packed values from `group_index` into `dst[..count]` for a compile-time
    /// `WIDTH` in `1..=8` (zero heap allocation).
    #[inline(always)]
    pub(crate) fn unpack_group_u32_const<const WIDTH: usize>(
        &self,
        group_index: usize,
        count: usize,
        dst: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        const {
            assert!(
                WIDTH >= 1 && WIDTH <= 8,
                "unpack_group_u32_const requires bit width in 1..=8"
            );
        }
        assert_eq!(
            usize::from(self.bit_width),
            WIDTH,
            "unpack_group_u32_const WIDTH must match MiniBlockIds::bit_width"
        );
        if count == 0 {
            return;
        }
        if WIDTH == 8 {
            for (target, &source) in dst[..count]
                .iter_mut()
                .zip(self.packed_u8_group(group_index, count))
            {
                *target = u32::from(source);
            }
            return;
        }
        let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
        self.unpack_group_u8_const::<WIDTH>(group_index, count, &mut u8_buf);
        for (target, &source) in dst[..count].iter_mut().zip(&u8_buf[..count]) {
            *target = u32::from(source);
        }
    }

    /// Unpack `count` bit-packed values from `group_index` into `dst[..count]` for a compile-time
    /// `WIDTH` in `1..=8` (zero heap allocation).
    #[inline(always)]
    pub(crate) fn unpack_group_u16_const<const WIDTH: usize>(
        &self,
        group_index: usize,
        count: usize,
        dst: &mut [u16; MINI_BLOCK_ROWS],
    ) {
        const {
            assert!(
                WIDTH >= 1 && WIDTH <= 8,
                "unpack_group_u16_const requires bit width in 1..=8"
            );
        }
        assert_eq!(
            usize::from(self.bit_width),
            WIDTH,
            "unpack_group_u16_const WIDTH must match MiniBlockIds::bit_width"
        );
        if count == 0 {
            return;
        }
        if WIDTH == 8 {
            for (target, &source) in dst[..count]
                .iter_mut()
                .zip(self.packed_u8_group(group_index, count))
            {
                *target = u16::from(source);
            }
            return;
        }
        let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
        self.unpack_group_u8_const::<WIDTH>(group_index, count, &mut u8_buf);
        for (target, &source) in dst[..count].iter_mut().zip(&u8_buf[..count]) {
            *target = u16::from(source);
        }
    }

    /// Unpack `count` bit-packed values from `group_index` into `dst[..count]` for `bit_width <= 16`
    /// (zero heap allocation).
    #[inline]
    pub(crate) fn unpack_group_u16(
        &self,
        group_index: usize,
        group_row_count: usize,
        dst: &mut [u16; MINI_BLOCK_ROWS],
    ) {
        assert!(
            self.bit_width <= 16,
            "unpack_group_u16 requires bit_width <= 16, got {}",
            self.bit_width
        );
        if group_row_count == 0 {
            return;
        }
        if self.bit_width == 16 {
            let group_start = self.group_offsets[group_index] as usize;
            let bytes = &self.packed_data[group_start..group_start + group_row_count * 2];
            let (chunks, _) = bytes.as_chunks::<2>();
            for (target, &chunk) in dst.iter_mut().zip(chunks) {
                *target = u16::from_le_bytes(chunk);
            }
            return;
        }
        let mut u32_buf = [0u32; MINI_BLOCK_ROWS];
        self.unpack_group(group_index, group_row_count, &mut u32_buf);
        for (target, &source) in dst[..group_row_count]
            .iter_mut()
            .zip(&u32_buf[..group_row_count])
        {
            *target = narrow(source);
        }
    }

    /// Unpack `count` bit-packed values from `group_index` into `dst[..count]` for `bit_width <= 8`
    /// (zero heap allocation).
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn unpack_group_u8(
        &self,
        group_index: usize,
        count: usize,
        dst: &mut [u8; MINI_BLOCK_ROWS],
    ) {
        match self.bit_width {
            0 => dst[..count].fill(0),
            1 => self.unpack_group_u8_const::<1>(group_index, count, dst),
            2 => self.unpack_group_u8_const::<2>(group_index, count, dst),
            3 => self.unpack_group_u8_const::<3>(group_index, count, dst),
            4 => self.unpack_group_u8_const::<4>(group_index, count, dst),
            5 => self.unpack_group_u8_const::<5>(group_index, count, dst),
            6 => self.unpack_group_u8_const::<6>(group_index, count, dst),
            7 => self.unpack_group_u8_const::<7>(group_index, count, dst),
            8 => self.unpack_group_u8_const::<8>(group_index, count, dst),
            width => panic!("unpack_group_u8 requires bit_width <= 8, got {width}"),
        }
    }

    #[inline(always)]
    pub(crate) fn read_packed_lane(&self, group_index: usize, packed_lane: usize) -> u32 {
        let width = usize::from(self.bit_width);
        if width == 8 {
            return u32::from(
                self.packed_data[self.group_offsets[group_index] as usize + packed_lane],
            );
        }
        let bit_offset = packed_lane * width;
        let group_start = self.group_offsets[group_index] as usize + (bit_offset >> BYTE_SHIFT);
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
        let group_index = row_id >> MINI_BLOCK_ROW_SHIFT;
        let constant_id = self.group_constant[group_index];
        let lane = row_id & MINI_BLOCK_ROW_MASK;
        let packed_lane = if constant_id != PACKED_GROUP {
            if self.group_sparse_mask.is_empty() {
                return constant_id;
            }
            let exception_mask = self.group_sparse_mask[group_index];
            let lane_bit = 1u64 << lane;
            if (exception_mask & lane_bit) == 0 {
                return constant_id;
            }
            (exception_mask & (lane_bit - 1)).count_ones() as usize
        } else {
            lane
        };
        self.read_packed_lane(group_index, packed_lane)
    }

    /// Unpack `count` bit-packed values from `group_index` into `buffer[..count]` (zero heap
    /// allocation).
    ///
    /// Used for both full `GroupKind::Packed` groups (`count` rows) and the `k` exception IDs of a
    /// `GroupKind::Sparse` group (`count == exception_mask.count_ones()`).
    #[inline]
    pub(crate) fn unpack_group(
        &self,
        group_index: usize,
        group_row_count: usize,
        buffer: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        if group_row_count == 0 {
            return;
        }
        match self.bit_width {
            0 => {
                buffer[..group_row_count].fill(0);
                return;
            }
            1 => {
                self.unpack_group_u32_const::<1>(group_index, group_row_count, buffer);
                return;
            }
            bw @ 2..=8 => {
                dispatch_u8_width!(bw, WIDTH => {
                    self.unpack_group_u32_const::<WIDTH>(group_index, group_row_count, buffer);
                });
                return;
            }
            _ => {}
        }
        let width = usize::from(self.bit_width);
        let group_start = self.group_offsets[group_index] as usize;
        if width == 16 {
            let bytes = &self.packed_data[group_start..group_start + group_row_count * 2];
            let (chunks, _) = bytes.as_chunks::<2>();
            for (target, &chunk) in buffer.iter_mut().zip(chunks) {
                *target = u32::from(u16::from_le_bytes(chunk));
            }
            return;
        }
        let mask = self.id_mask;
        // Word-load fast paths hoist the `+8B` tail-padding slice check outside the loop:
        // `width <= 12` fits 4 IDs (<= 48 + 7 = 55 bits) per 8-byte load;
        // `13..=15` fits 3 IDs (<= 45 + 7 = 52 bits);
        // `17..=28` fits 2 IDs (<= 56 + 7 = 63 bits); `29..=32` unpacks 1 ID per load.
        let group_bytes = packed_group_bytes(group_row_count, width);
        let data = &self.packed_data[group_start..group_start + group_bytes + 8];
        let target = &mut buffer[..group_row_count];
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

    /// Unpack only the `exception_count` (`exception_mask.count_ones()`) exception IDs of a
    /// `GroupKind::Sparse` group into `buffer[..exception_count]` in ascending lane order (zero
    /// heap allocation).
    #[inline(always)]
    pub(crate) fn unpack_sparse_exceptions(
        &self,
        group_index: usize,
        exception_count: usize,
        buffer: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        self.unpack_group(group_index, exception_count, buffer);
    }

    /// Materialize all `count` dictionary IDs of a `GroupKind::Sparse` group into
    /// `buffer[..count]`.
    #[inline(always)]
    pub(crate) fn unpack_sparse_group(
        &self,
        group_index: usize,
        group_row_count: usize,
        base_id: u32,
        exception_mask: u64,
        buffer: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        let mut exception_buffer = [0u32; MINI_BLOCK_ROWS];
        let exception_count = exception_mask.count_ones() as usize;
        self.unpack_sparse_exceptions(group_index, exception_count, &mut exception_buffer);
        buffer[..group_row_count].fill(base_id);
        let mut mask = exception_mask;
        let mut exception_index = 0usize;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            buffer[lane] = exception_buffer[exception_index];
            exception_index += 1;
            mask &= mask - 1;
        }
    }

    /// Materialize all `count` dictionary IDs of group `group_index` (of kind `kind`, as returned
    /// by [`Self::group_kind`]) into `buffer[..count]`.
    #[inline(always)]
    pub(crate) fn unpack_group_ids(
        &self,
        group_index: usize,
        group_row_count: usize,
        kind: GroupKind,
        buffer: &mut [u32; MINI_BLOCK_ROWS],
    ) {
        match kind {
            GroupKind::Constant(constant_id) => buffer[..group_row_count].fill(constant_id),
            GroupKind::Packed => self.unpack_group(group_index, group_row_count, buffer),
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                self.unpack_sparse_group(
                    group_index,
                    group_row_count,
                    base_id,
                    exception_mask,
                    buffer,
                );
            }
        }
    }

    /// Exact wire byte count of the flat (classic or sparse) metadata section, excluding the
    /// leading `bit_width + group_count` (5 B) and trailing `packed_wire_len + packed_data`.
    fn flat_meta_len(&self) -> usize {
        let group_count = self.group_constant.len();
        let id_bytes = id_byte_width(usize::from(self.bit_width));
        if self.group_sparse_mask.is_empty() {
            let constant_groups = self
                .group_constant
                .iter()
                .filter(|&&constant_id| constant_id != PACKED_GROUP)
                .count();
            return group_count.div_ceil(8) + constant_groups * id_bytes;
        }
        assert_eq!(
            self.group_sparse_mask.len(),
            group_count,
            "a present sparse mask table has one entry per group"
        );
        let mut constant_groups = 0usize;
        let mut sparse_groups = 0usize;
        for (&constant_id, &exception_mask) in
            self.group_constant.iter().zip(&self.group_sparse_mask)
        {
            if exception_mask != 0 {
                sparse_groups += 1;
            } else if constant_id != PACKED_GROUP {
                constant_groups += 1;
            }
        }
        assert!(
            sparse_groups > 0,
            "sparse mode holds at least one Sparse group, as the reader requires"
        );
        group_count.div_ceil(4)
            + constant_groups * id_bytes
            + sparse_groups * (id_bytes + size_of::<u64>())
    }

    /// Exact wire byte count of the RLE group stream (`RLE_GROUPS_FLAG`), excluding the leading
    /// `bit_width + group_count` (5 B) and trailing `packed_wire_len + packed_data`.
    fn rle_stream_len(&self) -> usize {
        let mut sink = crate::util::wire::CountingSink::default();
        self.write_rle_stream(&mut sink);
        crate::util::u64_to_usize(sink.written_bytes())
    }

    /// Write the RLE group stream covering all `group_constant.len()` groups.
    fn write_rle_stream(&self, out: &mut impl WireSink) {
        let group_count = self.group_constant.len();
        let id_bytes = id_byte_width(usize::from(self.bit_width));
        let mut idx = 0usize;
        while idx < group_count {
            match self.group_kind(idx) {
                GroupKind::Constant(id) => {
                    let mut end = idx + 1;
                    while end < group_count && self.group_kind(end) == GroupKind::Constant(id) {
                        end += 1;
                    }
                    write_rle_run_tag(RLE_TAG_CONSTANT, end - idx, out);
                    out.extend_bytes(&id.to_le_bytes()[..id_bytes]);
                    idx = end;
                }
                GroupKind::Packed => {
                    let mut end = idx + 1;
                    while end < group_count && self.group_kind(end) == GroupKind::Packed {
                        end += 1;
                    }
                    write_rle_run_tag(RLE_TAG_PACKED, end - idx, out);
                    idx = end;
                }
                GroupKind::Sparse { .. } => {
                    let mut end = idx + 1;
                    while end < group_count
                        && matches!(self.group_kind(end), GroupKind::Sparse { .. })
                    {
                        end += 1;
                    }
                    write_rle_run_tag(RLE_TAG_SPARSE, end - idx, out);
                    for g in idx..end {
                        out.extend_bytes(&self.group_constant[g].to_le_bytes()[..id_bytes]);
                        out.extend_bytes(&self.group_sparse_mask[g].to_le_bytes());
                    }
                    idx = end;
                }
            }
        }
    }

    /// Exact wire byte count written by [`Self::write_wire`].
    pub(crate) fn wire_len(&self) -> usize {
        let flat_meta = self.flat_meta_len();
        let rle_meta = self.rle_stream_len();
        let meta_len = flat_meta.min(rle_meta);
        1 + size_of::<u32>() + meta_len + size_of::<u32>() + self.packed_wire_len as usize
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        let flat_meta = self.flat_meta_len();
        let rle_meta = self.rle_stream_len();
        let use_rle = rle_meta < flat_meta;
        if out.is_counting() {
            let meta_len = if use_rle { rle_meta } else { flat_meta };
            out.skip_bytes(
                1 + size_of::<u32>() + meta_len + size_of::<u32>() + self.packed_wire_len as usize,
            );
            return;
        }
        let group_count = self.group_constant.len();
        if use_rle {
            out.push_byte(self.bit_width | RLE_GROUPS_FLAG);
            out.write_u32_le(narrow(group_count));
            self.write_rle_stream(out);
            out.write_u32_le(self.packed_wire_len);
            out.extend_bytes(&self.packed_data[..self.packed_wire_len as usize]);
            return;
        }
        let id_bytes = id_byte_width(usize::from(self.bit_width));
        if self.group_sparse_mask.is_empty() {
            self.write_wire_classic(group_count, id_bytes, out);
            return;
        }
        assert_eq!(
            self.group_sparse_mask.len(),
            group_count,
            "a present sparse mask table has one entry per group"
        );
        assert!(
            self.group_sparse_mask.iter().any(|&mask| mask != 0),
            "sparse mode holds at least one Sparse group, as the reader requires"
        );
        out.push_byte(self.bit_width | SPARSE_MODE_FLAG);
        out.write_u32_le(narrow(group_count));
        let kind_table_bytes = group_count.div_ceil(4);
        for byte_index in 0..kind_table_bytes {
            let mut byte = 0u8;
            let base_group = byte_index * 4;
            for slot in 0..4 {
                let group_index = base_group + slot;
                if group_index < group_count {
                    let tag = if self.group_constant[group_index] == PACKED_GROUP {
                        GROUP_KIND_PACKED
                    } else if self.group_sparse_mask[group_index] != 0 {
                        GROUP_KIND_SPARSE
                    } else {
                        GROUP_KIND_CONSTANT
                    };
                    byte |= tag << (slot * 2);
                }
            }
            out.push_byte(byte);
        }
        for (group_index, &constant_id) in self.group_constant.iter().enumerate() {
            if constant_id != PACKED_GROUP && self.group_sparse_mask[group_index] == 0 {
                out.extend_bytes(&constant_id.to_le_bytes()[..id_bytes]);
            }
        }
        for (group_index, &exception_mask) in self.group_sparse_mask.iter().enumerate() {
            if exception_mask != 0 {
                out.extend_bytes(&self.group_constant[group_index].to_le_bytes()[..id_bytes]);
                out.extend_bytes(&exception_mask.to_le_bytes());
            }
        }
        out.write_u32_le(self.packed_wire_len);
        out.extend_bytes(&self.packed_data[..self.packed_wire_len as usize]);
    }

    fn write_wire_classic(&self, group_count: usize, id_bytes: usize, out: &mut impl WireSink) {
        out.push_byte(self.bit_width);
        out.write_u32_le(narrow(group_count));
        let bitmap_bytes = group_count.div_ceil(8);
        for byte_index in 0..bitmap_bytes {
            let mut byte = 0u8;
            let base_group = byte_index * 8;
            for bit in 0..8 {
                if base_group + bit < group_count
                    && self.group_constant[base_group + bit] != PACKED_GROUP
                {
                    byte |= 1u8 << bit;
                }
            }
            out.push_byte(byte);
        }
        for &constant_id in &self.group_constant {
            if constant_id != PACKED_GROUP {
                out.extend_bytes(&constant_id.to_le_bytes()[..id_bytes]);
            }
        }
        out.write_u32_le(self.packed_wire_len);
        out.extend_bytes(&self.packed_data[..self.packed_wire_len as usize]);
    }

    /// Deserialize and fully validate a `MiniBlockIds` array from `reader`, invoking `on_group`
    /// once per 64-row group with its validated unpacked IDs (`&[]` for `Constant`,
    /// `exception_count` exception IDs for `Sparse`, `group_row_count` IDs for `Packed`).
    ///
    /// Every constant, sparse base, sparse exception, and bit-packed dictionary ID is verified to
    /// be strictly less than `id_count` (and sparse exceptions strictly distinct from `base_id`)
    /// before `on_group` sees it. Wire length and trailing padding bits are verified before
    /// allocating `packed_data` so malformed inputs cannot trigger oversized reservations.
    pub(crate) fn read_wire_with(
        reader: &mut WireReader<'_>,
        row_count: usize,
        id_count: usize,
        mut on_group: impl FnMut(usize, GroupKind, &[u32]) -> Result<(), FrseError>,
    ) -> Result<Self, FrseError> {
        let shape = MiniBlockShape::new(row_count, id_count);
        let parsed = parse_and_precheck_wire(reader, shape)?;
        if shape.width() == 8
            && shape.id_count() < 256
            && parsed
                .raw_packed
                .iter()
                .any(|&byte| usize::from(byte) >= shape.id_count())
        {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed ID out of anchor bounds",
            });
        }
        let tables = Self::read_wire_group_tables(&parsed, shape)?;
        let raw_packed = parsed.raw_packed;

        let packed_len = raw_packed.len();
        let packed_data = if packed_len > 0 {
            let padded_len = packed_len.checked_add(8).ok_or(FrseError::CorruptBlock {
                detail: "mini-block padded payload overflow",
            })?;
            let mut buffer = Vec::with_capacity(padded_len);
            buffer.extend_from_slice(raw_packed);
            buffer.resize(padded_len, 0);
            buffer
        } else {
            Vec::new()
        };

        let mini = Self {
            bit_width: shape.bit_width,
            group_constant: tables.constant,
            group_sparse_mask: tables.sparse_mask,
            group_offsets: tables.group_offsets,
            packed_data,
            packed_wire_len: narrow(packed_len),
            id_mask: bit_mask(shape.bit_width),
        };
        assert_eq!(
            mini.group_constant.len(),
            shape.group_count(),
            "one table entry per 64-row group"
        );
        let expected_rle = mini.rle_stream_len() < mini.flat_meta_len();
        if parsed.is_rle() != expected_rle {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block RLE encoding",
            });
        }
        mini.validate_and_visit_groups(shape, &mut on_group)?;
        Ok(mini)
    }

    /// Deserialize a `MiniBlockIds` array from a trusted wire buffer in `O(num_groups)` time
    /// without unpacking per-row IDs.
    ///
    /// Still validates the header, kind table, group count, constant/sparse metadata, and exact
    /// packed payload bounds before allocating `packed_data`.
    pub(crate) fn read_wire_trusted(
        reader: &mut WireReader<'_>,
        row_count: usize,
        id_count: usize,
    ) -> Result<Self, FrseError> {
        let shape = MiniBlockShape::new(row_count, id_count);
        let parsed = parse_and_precheck_wire(reader, shape)?;
        let tables = Self::read_wire_group_tables(&parsed, shape)?;
        let raw_packed = parsed.raw_packed;

        let packed_len = raw_packed.len();
        let packed_data = if packed_len > 0 {
            let padded_len = packed_len.checked_add(8).ok_or(FrseError::CorruptBlock {
                detail: "mini-block padded payload overflow",
            })?;
            let mut buffer = Vec::with_capacity(padded_len);
            buffer.extend_from_slice(raw_packed);
            buffer.resize(padded_len, 0);
            buffer
        } else {
            Vec::new()
        };

        let mini = Self {
            bit_width: shape.bit_width,
            group_constant: tables.constant,
            group_sparse_mask: tables.sparse_mask,
            group_offsets: tables.group_offsets,
            packed_data,
            packed_wire_len: narrow(packed_len),
            id_mask: bit_mask(shape.bit_width),
        };
        assert_eq!(
            mini.group_constant.len(),
            shape.group_count(),
            "one table entry per 64-row group"
        );
        Ok(mini)
    }

    #[cfg(test)]
    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        row_count: usize,
        id_count: usize,
    ) -> Result<Self, FrseError> {
        Self::read_wire_with(reader, row_count, id_count, |_, _, _| Ok(()))
    }

    /// Builds the per-group tables from the prechecked wire sections, rejecting out-of-range
    /// constant/8-bit IDs, non-zero trailing padding bits on partial packed/sparse groups, and
    /// packed groups that do not exactly cover the packed payload—all before allocating
    /// `packed_data`.
    fn read_wire_group_tables(
        parsed: &ParsedMiniBlockWire<'_>,
        shape: MiniBlockShape,
    ) -> Result<GroupTablesBuilder, FrseError> {
        let mut tables = GroupTablesBuilder::new(
            shape.group_count(),
            parsed.has_sparse,
            parsed.has_packed_or_sparse,
        );
        let packed_offset = match parsed.layout {
            ParsedWireLayout::Flat(flat) => read_wire_group_tables_flat(
                flat,
                parsed.raw_packed,
                parsed.has_sparse,
                shape,
                &mut tables,
            )?,
            ParsedWireLayout::Rle { rle_raw } => {
                read_wire_group_tables_rle(rle_raw, parsed.raw_packed, shape, &mut tables)?
            }
        };
        if packed_offset != parsed.raw_packed.len() {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block packed groups do not cover the packed payload",
            });
        }
        Ok(tables)
    }

    /// Sum uncompressed row lengths directly from borrowed `MiniBlockIds` wire bytes with **zero
    /// heap allocation** (used by
    /// [`FrseBlockRef::total_raw_bytes`](crate::FrseBlockRef::total_raw_bytes)).
    pub(crate) fn sum_wire_lengths(
        reader: &mut WireReader<'_>,
        row_count: usize,
        id_count: usize,
        mut anchor_len: impl FnMut(usize) -> Result<u32, FrseError>,
    ) -> Result<u32, FrseError> {
        let shape = MiniBlockShape::new(row_count, id_count);
        let ParsedMiniBlockWire {
            has_sparse,
            layout,
            raw_packed,
            ..
        } = parse_and_precheck_wire(reader, shape)?;
        let (total_bytes, packed_offset) = match layout {
            ParsedWireLayout::Flat(flat) => {
                sum_wire_lengths_flat(flat, raw_packed, has_sparse, shape, &mut anchor_len)?
            }
            ParsedWireLayout::Rle { rle_raw } => {
                sum_wire_lengths_rle(rle_raw, raw_packed, shape, &mut anchor_len)?
            }
        };
        assert_eq!(
            packed_offset,
            raw_packed.len(),
            "the prechecked packed length is the sum of the packed and sparse group sizes"
        );
        Ok(total_bytes)
    }

    /// Check every decoded packed and sparse-exception id against `shape.id_count`, every sparse
    /// exception against its group's base id, and invoke `on_group` once per group with its
    /// validated unpacked IDs so callers do not unpack a second time.
    fn validate_and_visit_groups(
        &self,
        shape: MiniBlockShape,
        on_group: &mut impl FnMut(usize, GroupKind, &[u32]) -> Result<(), FrseError>,
    ) -> Result<(), FrseError> {
        let id_count = shape.id_count();
        assert_eq!(
            self.group_constant.len(),
            shape.group_count(),
            "the tables were built from this shape"
        );
        // Every `bit_width`-bit value is a valid id when `id_count` is exactly `2^bit_width`, and
        // `read_wire_group_tables` already range-checked 8-bit ids on the raw bytes.
        let ids_fill_width = shape.width() > 0 && (1u64 << shape.width()) == id_count as u64;
        let check_packed = !ids_fill_width && self.bit_width != 8;
        let mut group_buffer = [0u32; MINI_BLOCK_ROWS];
        for group_index in 0..self.group_constant.len() {
            let kind = self.group_kind(group_index);
            match kind {
                GroupKind::Constant(_) => {
                    on_group(group_index, kind, &[])?;
                }
                GroupKind::Packed => {
                    let group_row_count = shape.group_row_count(group_index);
                    self.unpack_group(group_index, group_row_count, &mut group_buffer);
                    let unpacked = &group_buffer[..group_row_count];
                    if check_packed {
                        for &id in unpacked {
                            if (id as usize) >= id_count {
                                return Err(FrseError::CorruptBlock {
                                    detail: "mini-block packed ID out of anchor bounds",
                                });
                            }
                        }
                    }
                    on_group(group_index, kind, unpacked)?;
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    let exception_count = exception_mask.count_ones() as usize;
                    self.unpack_sparse_exceptions(group_index, exception_count, &mut group_buffer);
                    let exceptions = &group_buffer[..exception_count];
                    for &id in exceptions {
                        if check_packed && (id as usize) >= id_count {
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
                    on_group(group_index, kind, exceptions)?;
                }
            }
        }
        Ok(())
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

/// Fixed header + 2-bit group-kind table wire bytes for sparse-mode `MiniBlockIds`:
/// `bit_width (1) + group_count (4) + kind_table (ceil(group_count / 4)) + packed_len (4)`.
#[inline]
pub(crate) const fn sparse_wire_header_bytes(group_count: usize) -> usize {
    size_of::<u8>() + size_of::<u32>() + group_count.div_ceil(4) + size_of::<u32>()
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

/// Wire bytes of one whole id (a Constant group's id or a Sparse group's base id) at `bit_width`.
/// A width-0 table (one distinct id) still stores each id in one byte, so the floor of 1 is part
/// of the wire format, not a divide-by-zero guard.
#[inline]
pub(crate) const fn id_byte_width(bit_width: usize) -> usize {
    let bytes = bit_width.div_ceil(8);
    if bytes == 0 { 1 } else { bytes }
}

#[inline]
pub(crate) const fn sparse_group_wire_len(
    exception_count: usize,
    width: usize,
    id_bytes: usize,
) -> usize {
    id_bytes + size_of::<u64>() + packed_group_bytes(exception_count, width)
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
    assert!(
        width >= 1,
        "width-0 tables hold only Constant groups, which pack no ids"
    );
    assert!(width <= 32, "mini-block ids are at most 32 bits wide");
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
fn find_sparse_candidate(
    slice: &[u32],
    width: usize,
    id_bytes: usize,
) -> Option<(u32, u64, usize)> {
    let group_row_count = slice.len();
    assert!(
        group_row_count <= MINI_BLOCK_ROWS,
        "the exception mask has one bit per row of a single group"
    );
    let dense_bytes = packed_group_bytes(group_row_count, width);
    if group_row_count <= 1 || sparse_group_wire_len(1, width, id_bytes) >= dense_bytes {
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
    let sparse_bytes = sparse_group_wire_len(exception_count, width, id_bytes);
    if sparse_bytes >= dense_bytes {
        return None;
    }
    let mut exception_mask = 0u64;
    for (lane, &id) in slice.iter().enumerate() {
        if id != best_id {
            exception_mask |= 1u64 << lane;
        }
    }
    // Write-side pair of `precheck_sparse_meta`, which rejects masks that miscount the exceptions.
    assert_eq!(
        exception_mask.count_ones() as usize,
        exception_count,
        "every row not holding best_id is an exception lane"
    );
    Some((best_id, exception_mask, dense_bytes - sparse_bytes))
}

enum GroupPlan {
    Const(u32),
    Packed,
    Sparse { base_id: u32, exception_mask: u64 },
}

#[derive(Clone, Copy)]
struct FlatWireSections<'a> {
    kind_bytes: &'a [u8],
    constant_raw: &'a [u8],
    sparse_raw: &'a [u8],
}

enum ParsedWireLayout<'a> {
    Flat(FlatWireSections<'a>),
    Rle { rle_raw: &'a [u8] },
}

struct ParsedMiniBlockWire<'a> {
    has_sparse: bool,
    layout: ParsedWireLayout<'a>,
    raw_packed: &'a [u8],
    has_packed_or_sparse: bool,
}

impl ParsedMiniBlockWire<'_> {
    #[inline]
    const fn is_rle(&self) -> bool {
        matches!(self.layout, ParsedWireLayout::Rle { .. })
    }
}

#[inline]
fn write_rle_run_tag(tag_kind: u8, run_groups: usize, out: &mut impl WireSink) {
    assert!(run_groups >= 1, "RLE group run must cover at least 1 group");
    let shifted = tag_kind << 6;
    if run_groups < 64 {
        out.push_byte(shifted | narrow::<u8, _>(run_groups - 1));
    } else {
        out.push_byte(shifted | 0x3F);
        out.write_varint_u32(narrow(run_groups - 64));
    }
}

#[inline]
fn read_rle_run_tag(reader: &mut WireReader<'_>) -> Result<(u8, usize), FrseError> {
    let tag = reader.read_u8()?;
    let tag_kind = tag >> 6;
    if tag_kind > RLE_TAG_SPARSE {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block RLE stream contains reserved tag 3",
        });
    }
    let low = usize::from(tag & 0x3F);
    let run_groups = if low < 63 {
        low + 1
    } else {
        let extra = reader.read_varint_u32()? as usize;
        64usize.checked_add(extra).ok_or(FrseError::CorruptBlock {
            detail: "mini-block RLE run length overflow",
        })?
    };
    Ok((tag_kind, run_groups))
}

/// What a mini-block array read from the wire must match: the block's row count and the number of
/// ids (anchors) its rows index, which fix the id bit width and the group count.
#[derive(Clone, Copy, Debug)]
struct MiniBlockShape {
    row_count: u32,
    id_count: u32,
    bit_width: u8,
}

impl MiniBlockShape {
    /// Shape of a `row_count`-row array indexing `id_count` ids (both bounded by `u32` block
    /// header fields).
    fn new(row_count: usize, id_count: usize) -> Self {
        Self {
            row_count: narrow(row_count),
            id_count: narrow(id_count),
            bit_width: id_bit_width(id_count),
        }
    }

    #[inline]
    fn row_count(self) -> usize {
        self.row_count as usize
    }

    #[inline]
    fn id_count(self) -> usize {
        self.id_count as usize
    }

    /// Id bit width, widened once for index math.
    #[inline]
    fn width(self) -> usize {
        usize::from(self.bit_width)
    }

    /// Wire bytes of one whole id ([`id_byte_width`]).
    #[inline]
    fn id_bytes(self) -> usize {
        id_byte_width(self.width())
    }

    #[inline]
    fn group_count(self) -> usize {
        self.row_count().div_ceil(MINI_BLOCK_ROWS)
    }

    #[inline]
    fn group_row_count(self, group_index: usize) -> usize {
        group_row_count(self.row_count(), group_index)
    }
}

/// One Sparse group's wire metadata entry: its base id, then its 8-byte LE exception lane mask.
struct SparseEntry {
    base_id: u32,
    exception_mask: u64,
}

impl SparseEntry {
    /// Decode the next `id_bytes + 8`-byte entry from `entries`, which the wire parser sized to
    /// hold one entry per Sparse group.
    #[inline]
    fn next(entries: &mut std::slice::ChunksExact<'_, u8>, id_bytes: usize) -> Self {
        let entry = entries
            .next()
            .expect("the sparse metadata holds one entry per Sparse group");
        let mut mask_le = [0u8; 8];
        mask_le.copy_from_slice(&entry[id_bytes..]);
        Self {
            base_id: decode_le_id(&entry[..id_bytes]),
            exception_mask: u64::from_le_bytes(mask_le),
        }
    }
}

#[inline]
fn read_group_kind_tag(kind_bytes: &[u8], group_index: usize, has_sparse: bool) -> u8 {
    if has_sparse {
        (kind_bytes[group_index >> 2] >> ((group_index & 3) * 2)) & 0x03
    } else if ((kind_bytes[group_index >> BYTE_SHIFT] >> (group_index & BYTE_BIT_MASK)) & 1) != 0 {
        GROUP_KIND_CONSTANT
    } else {
        GROUP_KIND_PACKED
    }
}

/// Pre-validate the mini-block header, kind table, constant/sparse metadata, and packed payload
/// bounds directly on borrowed wire bytes **before** allocating any per-group vectors.
fn parse_and_precheck_wire<'a>(
    reader: &mut WireReader<'a>,
    shape: MiniBlockShape,
) -> Result<ParsedMiniBlockWire<'a>, FrseError> {
    let raw_width = reader.read_u8()?;
    let has_sparse = (raw_width & SPARSE_MODE_FLAG) != 0;
    let has_rle = (raw_width & RLE_GROUPS_FLAG) != 0;
    if has_sparse && has_rle {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block SPARSE_MODE_FLAG and RLE_GROUPS_FLAG cannot both be set",
        });
    }
    let bit_width = raw_width & !(SPARSE_MODE_FLAG | RLE_GROUPS_FLAG);
    if bit_width != shape.bit_width {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block bit_width does not match the anchor count",
        });
    }
    let group_count = reader.read_u32_le()? as usize;
    if group_count != shape.group_count() {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block group count does not match num_rows",
        });
    }

    if has_rle {
        parse_rle_wire(reader, shape)
    } else if has_sparse {
        parse_sparse_wire(reader, shape)
    } else {
        parse_classic_wire(reader, shape)
    }
}

fn precheck_rle_packed_run(
    run_groups: usize,
    next_group: usize,
    shape: MiniBlockShape,
) -> Result<usize, FrseError> {
    let width = shape.width();
    if width == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "packed mini-block group with zero bit_width",
        });
    }
    let group_count = shape.group_count();
    let last_is_partial = next_group == group_count;
    let full_count = if last_is_partial {
        run_groups - 1
    } else {
        run_groups
    };
    let full_bytes = full_count
        .checked_mul(packed_group_bytes(MINI_BLOCK_ROWS, width))
        .ok_or(FrseError::CorruptBlock {
            detail: "mini-block packed size overflow",
        })?;
    let tail_bytes = if last_is_partial {
        packed_group_bytes(shape.group_row_count(group_count - 1), width)
    } else {
        0
    };
    full_bytes
        .checked_add(tail_bytes)
        .ok_or(FrseError::CorruptBlock {
            detail: "mini-block packed size overflow",
        })
}

fn precheck_rle_sparse_run(
    reader: &mut WireReader<'_>,
    start_group: usize,
    run_groups: usize,
    shape: MiniBlockShape,
) -> Result<(usize, usize), FrseError> {
    let width = shape.width();
    if width == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "sparse mini-block mode with zero bit_width",
        });
    }
    let id_bytes = shape.id_bytes();
    let id_count = shape.id_count();
    let mut run_packed = 0usize;
    let mut run_savings = 0usize;
    for offset in 0..run_groups {
        let group_row_count = shape.group_row_count(start_group + offset);
        let base_id = decode_le_id(reader.read_bytes(id_bytes)?);
        let exception_mask = reader.read_u64_le()?;
        if base_id == PACKED_GROUP || (base_id as usize) >= id_count {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse base ID out of anchor bounds",
            });
        }
        if group_row_count < MINI_BLOCK_ROWS && (exception_mask >> group_row_count) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block sparse exc_mask has out-of-range lane bits",
            });
        }
        let exception_count = exception_mask.count_ones() as usize;
        if exception_count == 0 || exception_count >= group_row_count {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse exception count",
            });
        }
        let sparse_bytes = sparse_group_wire_len(exception_count, width, id_bytes);
        let dense_bytes = packed_group_bytes(group_row_count, width);
        if sparse_bytes >= dense_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse group is not smaller than packed",
            });
        }
        run_savings += dense_bytes - sparse_bytes;
        run_packed = run_packed
            .checked_add(packed_group_bytes(exception_count, width))
            .ok_or(FrseError::CorruptBlock {
                detail: "mini-block packed size overflow",
            })?;
    }
    Ok((run_packed, run_savings))
}

#[derive(Default)]
struct RlePrecheckCounts {
    constant_groups: usize,
    sparse_groups: usize,
    packed_groups: usize,
    expected_packed: usize,
    total_sparse_savings: usize,
}

fn check_no_adjacent_rle_dup(
    prev: &mut Option<(u8, u32)>,
    cur: (u8, u32),
) -> Result<(), FrseError> {
    if *prev == Some(cur) {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical adjacent identical mini-block RLE runs",
        });
    }
    *prev = Some(cur);
    Ok(())
}

fn precheck_rle_stream(
    reader: &mut WireReader<'_>,
    shape: MiniBlockShape,
) -> Result<RlePrecheckCounts, FrseError> {
    let group_count = shape.group_count();
    let id_bytes = shape.id_bytes();
    let id_count = shape.id_count();
    let mut counts = RlePrecheckCounts::default();
    let mut group_index = 0usize;
    let mut prev_run: Option<(u8, u32)> = None;

    while group_index < group_count {
        let (tag_kind, run_groups) = read_rle_run_tag(reader)?;
        let next_group = group_index
            .checked_add(run_groups)
            .filter(|&n| n <= group_count)
            .ok_or(FrseError::CorruptBlock {
                detail: "mini-block RLE run exceeds group count",
            })?;
        match tag_kind {
            RLE_TAG_CONSTANT => {
                let id = decode_le_id(reader.read_bytes(id_bytes)?);
                if id == PACKED_GROUP || (id as usize) >= id_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block constant ID out of anchor bounds",
                    });
                }
                check_no_adjacent_rle_dup(&mut prev_run, (RLE_TAG_CONSTANT, id))?;
                counts.constant_groups += run_groups;
            }
            RLE_TAG_PACKED => {
                check_no_adjacent_rle_dup(&mut prev_run, (RLE_TAG_PACKED, 0))?;
                let run_bytes = precheck_rle_packed_run(run_groups, next_group, shape)?;
                counts.expected_packed = counts.expected_packed.checked_add(run_bytes).ok_or(
                    FrseError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    },
                )?;
                counts.packed_groups += run_groups;
            }
            RLE_TAG_SPARSE => {
                check_no_adjacent_rle_dup(&mut prev_run, (RLE_TAG_SPARSE, 0))?;
                let (run_packed, run_savings) =
                    precheck_rle_sparse_run(reader, group_index, run_groups, shape)?;
                counts.total_sparse_savings += run_savings;
                counts.expected_packed = counts.expected_packed.checked_add(run_packed).ok_or(
                    FrseError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    },
                )?;
                counts.sparse_groups += run_groups;
            }
            _ => unreachable!("read_rle_run_tag rejects tag 3"),
        }
        group_index = next_group;
    }
    Ok(counts)
}

fn parse_rle_wire<'a>(
    reader: &mut WireReader<'a>,
    shape: MiniBlockShape,
) -> Result<ParsedMiniBlockWire<'a>, FrseError> {
    let group_count = shape.group_count();
    let id_bytes = shape.id_bytes();
    let rle_start = reader.position();
    let counts = precheck_rle_stream(reader, shape)?;

    if counts.sparse_groups > 0
        && counts.total_sparse_savings <= extra_kind_table_bytes(group_count)
    {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical mini-block sparse layout does not save wire bytes",
        });
    }

    let rle_raw = reader.slice_from(rle_start);
    let flat_meta_len = if counts.sparse_groups > 0 {
        group_count.div_ceil(4)
            + counts.constant_groups * id_bytes
            + counts.sparse_groups * (id_bytes + size_of::<u64>())
    } else {
        group_count.div_ceil(8) + counts.constant_groups * id_bytes
    };
    if rle_raw.len() >= flat_meta_len {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical mini-block RLE encoding does not save wire bytes",
        });
    }

    let raw_packed = read_packed_payload(reader, counts.expected_packed)?;
    Ok(ParsedMiniBlockWire {
        has_sparse: counts.sparse_groups > 0,
        layout: ParsedWireLayout::Rle { rle_raw },
        raw_packed,
        has_packed_or_sparse: counts.packed_groups > 0 || counts.sparse_groups > 0,
    })
}

fn read_wire_group_tables_flat(
    flat: FlatWireSections<'_>,
    raw_packed: &[u8],
    has_sparse: bool,
    shape: MiniBlockShape,
    tables: &mut GroupTablesBuilder,
) -> Result<usize, FrseError> {
    let id_bytes = shape.id_bytes();
    let width = shape.width();
    let mut sparse_entries = flat.sparse_raw.chunks_exact(id_bytes + 8);
    let mut constant_offset = 0usize;
    let mut packed_offset = 0usize;
    for group_index in 0..shape.group_count() {
        match read_group_kind_tag(flat.kind_bytes, group_index, has_sparse) {
            GROUP_KIND_CONSTANT => {
                let id = read_constant_id(flat.constant_raw, &mut constant_offset, shape)?;
                tables.push_constant(id);
            }
            GROUP_KIND_SPARSE => {
                let SparseEntry {
                    base_id,
                    exception_mask,
                } = SparseEntry::next(&mut sparse_entries, id_bytes);
                let exception_count = exception_mask.count_ones() as usize;
                tables.push_sparse(base_id, exception_mask, packed_offset_u32(packed_offset)?);
                packed_offset +=
                    check_packed_group_padding(raw_packed, packed_offset, exception_count, width)?;
            }
            GROUP_KIND_PACKED => {
                tables.push_packed(packed_offset_u32(packed_offset)?);
                packed_offset += check_packed_group_padding(
                    raw_packed,
                    packed_offset,
                    shape.group_row_count(group_index),
                    width,
                )?;
            }
            _ => unreachable!("kind tags were validated above"),
        }
    }
    assert_eq!(constant_offset, flat.constant_raw.len());
    assert_eq!(sparse_entries.len(), 0);
    Ok(packed_offset)
}

fn read_wire_group_tables_rle(
    rle_raw: &[u8],
    raw_packed: &[u8],
    shape: MiniBlockShape,
    tables: &mut GroupTablesBuilder,
) -> Result<usize, FrseError> {
    let id_bytes = shape.id_bytes();
    let width = shape.width();
    let mut rle_reader = WireReader::new(rle_raw);
    let mut group_index = 0usize;
    let mut packed_offset = 0usize;
    while group_index < shape.group_count() {
        let (tag_kind, run_groups) = read_rle_run_tag(&mut rle_reader)?;
        match tag_kind {
            RLE_TAG_CONSTANT => {
                let id = decode_le_id(rle_reader.read_bytes(id_bytes)?);
                for _ in 0..run_groups {
                    tables.push_constant(id);
                }
                group_index += run_groups;
            }
            RLE_TAG_PACKED => {
                for _ in 0..run_groups {
                    tables.push_packed(packed_offset_u32(packed_offset)?);
                    packed_offset += check_packed_group_padding(
                        raw_packed,
                        packed_offset,
                        shape.group_row_count(group_index),
                        width,
                    )?;
                    group_index += 1;
                }
            }
            RLE_TAG_SPARSE => {
                for _ in 0..run_groups {
                    let base_id = decode_le_id(rle_reader.read_bytes(id_bytes)?);
                    let exception_mask = rle_reader.read_u64_le()?;
                    let exception_count = exception_mask.count_ones() as usize;
                    tables.push_sparse(base_id, exception_mask, packed_offset_u32(packed_offset)?);
                    packed_offset += check_packed_group_padding(
                        raw_packed,
                        packed_offset,
                        exception_count,
                        width,
                    )?;
                    group_index += 1;
                }
            }
            _ => unreachable!("RLE tags were validated in parse_rle_wire"),
        }
    }
    assert_eq!(rle_reader.remaining(), 0);
    Ok(packed_offset)
}

fn sum_wire_lengths_flat(
    flat: FlatWireSections<'_>,
    raw_packed: &[u8],
    has_sparse: bool,
    shape: MiniBlockShape,
    anchor_len: &mut impl FnMut(usize) -> Result<u32, FrseError>,
) -> Result<(u32, usize), FrseError> {
    const OVERFLOW: FrseError = FrseError::CorruptBlock {
        detail: "WholeDictionary total uncompressed length overflow",
    };
    let id_bytes = shape.id_bytes();
    let width = shape.width();
    let mut sparse_entries = flat.sparse_raw.chunks_exact(id_bytes + 8);
    let mut constant_position = 0usize;
    let mut total_bytes = 0u32;
    let mut packed_offset = 0usize;
    for group_index in 0..shape.group_count() {
        let group_row_count = shape.group_row_count(group_index);
        let tag = read_group_kind_tag(flat.kind_bytes, group_index, has_sparse);
        match tag {
            GROUP_KIND_CONSTANT => {
                let id = read_constant_id(flat.constant_raw, &mut constant_position, shape)?;
                let group_bytes = anchor_len(id as usize)?
                    .checked_mul(narrow(group_row_count))
                    .ok_or(OVERFLOW)?;
                total_bytes = total_bytes.checked_add(group_bytes).ok_or(OVERFLOW)?;
            }
            GROUP_KIND_SPARSE | GROUP_KIND_PACKED => {
                let (packed_ids, base_id) = if tag == GROUP_KIND_SPARSE {
                    let SparseEntry {
                        base_id,
                        exception_mask,
                    } = SparseEntry::next(&mut sparse_entries, id_bytes);
                    let exception_count = exception_mask.count_ones() as usize;
                    let base_bytes = anchor_len(base_id as usize)?
                        .checked_mul(narrow(group_row_count - exception_count))
                        .ok_or(OVERFLOW)?;
                    total_bytes = total_bytes.checked_add(base_bytes).ok_or(OVERFLOW)?;
                    (exception_count, Some(base_id as usize))
                } else {
                    (group_row_count, None)
                };
                let packed_bytes = packed_group_bytes(packed_ids, width);
                let group_slice = &raw_packed[packed_offset..packed_offset + packed_bytes];
                packed_offset += packed_bytes;
                total_bytes = sum_packed_slice_lengths(
                    group_slice,
                    packed_ids,
                    shape,
                    base_id,
                    total_bytes,
                    anchor_len,
                )?;
            }
            _ => unreachable!("kind tags were validated above"),
        }
    }
    assert_eq!(constant_position, flat.constant_raw.len());
    Ok((total_bytes, packed_offset))
}

fn sum_wire_lengths_rle(
    rle_raw: &[u8],
    raw_packed: &[u8],
    shape: MiniBlockShape,
    anchor_len: &mut impl FnMut(usize) -> Result<u32, FrseError>,
) -> Result<(u32, usize), FrseError> {
    const OVERFLOW: FrseError = FrseError::CorruptBlock {
        detail: "WholeDictionary total uncompressed length overflow",
    };
    let total_groups = shape.group_count();
    let (id_bytes, width) = (shape.id_bytes(), shape.width());
    let mut rle_reader = WireReader::new(rle_raw);
    let (mut group_index, mut total_bytes, mut packed_offset) = (0usize, 0u32, 0usize);
    while group_index < total_groups {
        let (tag_kind, run_groups) = read_rle_run_tag(&mut rle_reader)?;
        match tag_kind {
            RLE_TAG_CONSTANT => {
                let id = decode_le_id(rle_reader.read_bytes(id_bytes)?);
                let run_rows = if group_index + run_groups < total_groups {
                    run_groups * MINI_BLOCK_ROWS
                } else {
                    (run_groups - 1) * MINI_BLOCK_ROWS + shape.group_row_count(total_groups - 1)
                };
                let run_bytes = anchor_len(id as usize)?
                    .checked_mul(narrow(run_rows))
                    .ok_or(OVERFLOW)?;
                total_bytes = total_bytes.checked_add(run_bytes).ok_or(OVERFLOW)?;
                group_index += run_groups;
            }
            RLE_TAG_PACKED => {
                for _ in 0..run_groups {
                    let rows = shape.group_row_count(group_index);
                    let bytes = packed_group_bytes(rows, width);
                    let slice = &raw_packed[packed_offset..packed_offset + bytes];
                    packed_offset += bytes;
                    total_bytes = sum_packed_slice_lengths(
                        slice,
                        rows,
                        shape,
                        None,
                        total_bytes,
                        anchor_len,
                    )?;
                    group_index += 1;
                }
            }
            RLE_TAG_SPARSE => {
                for _ in 0..run_groups {
                    let rows = shape.group_row_count(group_index);
                    let base_id = decode_le_id(rle_reader.read_bytes(id_bytes)?);
                    let exc_count = rle_reader.read_u64_le()?.count_ones() as usize;
                    let base_bytes = anchor_len(base_id as usize)?
                        .checked_mul(narrow(rows - exc_count))
                        .ok_or(OVERFLOW)?;
                    total_bytes = total_bytes.checked_add(base_bytes).ok_or(OVERFLOW)?;
                    let bytes = packed_group_bytes(exc_count, width);
                    let slice = &raw_packed[packed_offset..packed_offset + bytes];
                    packed_offset += bytes;
                    total_bytes = sum_packed_slice_lengths(
                        slice,
                        exc_count,
                        shape,
                        Some(base_id as usize),
                        total_bytes,
                        anchor_len,
                    )?;
                    group_index += 1;
                }
            }
            _ => unreachable!("RLE tags were validated in parse_rle_wire"),
        }
    }
    Ok((total_bytes, packed_offset))
}

fn parse_classic_wire<'a>(
    reader: &mut WireReader<'a>,
    shape: MiniBlockShape,
) -> Result<ParsedMiniBlockWire<'a>, FrseError> {
    let width = shape.width();
    let group_count = shape.group_count();
    let constant_bitmap = reader.read_bytes(group_count.div_ceil(8))?;
    let tail_bits = group_count & BYTE_BIT_MASK;
    if tail_bits != 0
        && constant_bitmap
            .last()
            .is_some_and(|&byte| byte >> tail_bits != 0)
    {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block bitmap has non-zero padding bits",
        });
    }
    let constant_group_count: usize = constant_bitmap
        .iter()
        .map(|byte| byte.count_ones() as usize)
        .sum();
    assert!(
        constant_group_count <= group_count,
        "padding bits past group_count were rejected above"
    );
    let packed_group_count = group_count - constant_group_count;
    if width == 0 && packed_group_count > 0 {
        return Err(FrseError::CorruptBlock {
            detail: "packed mini-block group with zero bit_width",
        });
    }

    let expected_packed =
        parse_classic_wire_packed_len(constant_bitmap, shape, packed_group_count)?;

    let constant_bytes =
        constant_group_count
            .checked_mul(shape.id_bytes())
            .ok_or(FrseError::CorruptBlock {
                detail: "mini-block wire size overflow",
            })?;
    let required_wire = constant_bytes
        .checked_add(4)
        .and_then(|bytes| bytes.checked_add(expected_packed))
        .ok_or(FrseError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    reader.ensure_remaining(required_wire)?;

    let constant_raw = reader.read_bytes(constant_bytes)?;
    let raw_packed = read_packed_payload(reader, expected_packed)?;

    Ok(ParsedMiniBlockWire {
        has_sparse: false,
        layout: ParsedWireLayout::Flat(FlatWireSections {
            kind_bytes: constant_bitmap,
            constant_raw,
            sparse_raw: &[],
        }),
        raw_packed,
        has_packed_or_sparse: packed_group_count > 0,
    })
}

fn parse_sparse_wire<'a>(
    reader: &mut WireReader<'a>,
    shape: MiniBlockShape,
) -> Result<ParsedMiniBlockWire<'a>, FrseError> {
    if shape.width() == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "sparse mini-block mode with zero bit_width",
        });
    }
    let group_count = shape.group_count();
    let id_bytes = shape.id_bytes();
    let kind_bytes = reader.read_bytes(group_count.div_ceil(4))?;
    let tail_bits = (group_count & 3) * 2;
    if tail_bits != 0
        && kind_bytes
            .last()
            .is_some_and(|&byte| byte >> tail_bits != 0)
    {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block kind table has non-zero padding bits",
        });
    }

    let [packed_group_count, constant_group_count, sparse_group_count] =
        parse_sparse_wire_kind_counts(kind_bytes, group_count)?;
    if sparse_group_count == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical sparse mini-block flag with zero sparse groups",
        });
    }

    let constant_bytes =
        constant_group_count
            .checked_mul(id_bytes)
            .ok_or(FrseError::CorruptBlock {
                detail: "mini-block wire size overflow",
            })?;
    let sparse_entry_bytes = id_bytes + 8;
    let sparse_meta_bytes =
        sparse_group_count
            .checked_mul(sparse_entry_bytes)
            .ok_or(FrseError::CorruptBlock {
                detail: "mini-block wire size overflow",
            })?;
    let meta_wire = constant_bytes
        .checked_add(sparse_meta_bytes)
        .and_then(|bytes| bytes.checked_add(4))
        .ok_or(FrseError::CorruptBlock {
            detail: "mini-block wire size overflow",
        })?;
    reader.ensure_remaining(meta_wire)?;

    let constant_raw = reader.read_bytes(constant_bytes)?;
    let sparse_raw = reader.read_bytes(sparse_meta_bytes)?;
    let expected_packed = precheck_sparse_meta(kind_bytes, sparse_raw, shape)?;

    let raw_packed = read_packed_payload(reader, expected_packed)?;

    Ok(ParsedMiniBlockWire {
        has_sparse: true,
        layout: ParsedWireLayout::Flat(FlatWireSections {
            kind_bytes,
            constant_raw,
            sparse_raw,
        }),
        raw_packed,
        has_packed_or_sparse: packed_group_count > 0 || sparse_group_count > 0,
    })
}

/// Validate every Sparse group's metadata entry in `sparse_raw` (base id in range, exception mask
/// inside the group, canonical exception count and size) and return the packed payload length the
/// kind table implies.
fn precheck_sparse_meta(
    kind_bytes: &[u8],
    sparse_raw: &[u8],
    shape: MiniBlockShape,
) -> Result<usize, FrseError> {
    let width = shape.width();
    let id_bytes = shape.id_bytes();
    let id_count = shape.id_count();
    let group_count = shape.group_count();
    let mut sparse_entries = sparse_raw.chunks_exact(id_bytes + 8);
    let mut expected_packed = 0usize;
    let mut total_sparse_savings = 0usize;
    for group_index in 0..group_count {
        let group_row_count = shape.group_row_count(group_index);
        match read_group_kind_tag(kind_bytes, group_index, true) {
            GROUP_KIND_PACKED => {
                expected_packed = expected_packed
                    .checked_add(packed_group_bytes(group_row_count, width))
                    .ok_or(FrseError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    })?;
            }
            GROUP_KIND_CONSTANT => {}
            GROUP_KIND_SPARSE => {
                let SparseEntry {
                    base_id,
                    exception_mask,
                } = SparseEntry::next(&mut sparse_entries, id_bytes);
                if base_id == PACKED_GROUP || (base_id as usize) >= id_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block sparse base ID out of anchor bounds",
                    });
                }
                if group_row_count < MINI_BLOCK_ROWS && (exception_mask >> group_row_count) != 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "mini-block sparse exc_mask has out-of-range lane bits",
                    });
                }
                let exception_count = exception_mask.count_ones() as usize;
                if exception_count == 0 || exception_count >= group_row_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "non-canonical mini-block sparse exception count",
                    });
                }
                let sparse_bytes = sparse_group_wire_len(exception_count, width, id_bytes);
                let dense_bytes = packed_group_bytes(group_row_count, width);
                if sparse_bytes >= dense_bytes {
                    return Err(FrseError::CorruptBlock {
                        detail: "non-canonical mini-block sparse group is not smaller than packed",
                    });
                }
                total_sparse_savings += dense_bytes - sparse_bytes;
                expected_packed = expected_packed
                    .checked_add(packed_group_bytes(exception_count, width))
                    .ok_or(FrseError::CorruptBlock {
                        detail: "mini-block packed size overflow",
                    })?;
            }
            _ => unreachable!("kind tags were validated above"),
        }
    }
    assert_eq!(
        sparse_entries.len(),
        0,
        "parse_sparse_wire sized the sparse metadata to one entry per Sparse group"
    );
    if total_sparse_savings <= extra_kind_table_bytes(group_count) {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical mini-block sparse layout does not save wire bytes",
        });
    }
    Ok(expected_packed)
}

/// Packed payload length a classic (constant-or-packed) kind table implies: every packed group is
/// whole except possibly the last group.
fn parse_classic_wire_packed_len(
    constant_bitmap: &[u8],
    shape: MiniBlockShape,
    packed_group_count: usize,
) -> Result<usize, FrseError> {
    let width = shape.width();
    let group_count = shape.group_count();
    if packed_group_count == 0 {
        return Ok(0);
    }
    assert!(
        packed_group_count <= group_count,
        "packed groups are a subset of the groups"
    );
    let last_group = group_count - 1;
    let last_is_constant =
        ((constant_bitmap[last_group >> BYTE_SHIFT] >> (last_group & BYTE_BIT_MASK)) & 1) != 0;
    let full_packed = if last_is_constant {
        packed_group_count
    } else {
        packed_group_count - 1
    };
    let last_bytes = if last_is_constant {
        0
    } else {
        packed_group_bytes(shape.group_row_count(last_group), width)
    };
    full_packed
        .checked_mul(packed_group_bytes(MINI_BLOCK_ROWS, width))
        .and_then(|bytes| bytes.checked_add(last_bytes))
        .ok_or(FrseError::CorruptBlock {
            detail: "mini-block packed size overflow",
        })
}

/// Counts of each group kind in a sparse-mode kind table, indexed by tag
/// (`[packed, constant, sparse]`); rejects the reserved tag 3.
fn parse_sparse_wire_kind_counts(
    kind_bytes: &[u8],
    group_count: usize,
) -> Result<[usize; 3], FrseError> {
    let mut counts = [0usize; 3];
    for group_index in 0..group_count {
        let tag = read_group_kind_tag(kind_bytes, group_index, true);
        let Some(count) = counts.get_mut(usize::from(tag)) else {
            return Err(FrseError::CorruptBlock {
                detail: "mini-block kind table contains reserved tag 3",
            });
        };
        *count += 1;
    }
    assert_eq!(
        counts.iter().sum::<usize>(),
        group_count,
        "every group has exactly one kind"
    );
    Ok(counts)
}

/// Reads the `u32` packed payload length, which must equal the `expected_packed` length the
/// group tables imply, then borrows the payload.
fn read_packed_payload<'a>(
    reader: &mut WireReader<'a>,
    expected_packed: usize,
) -> Result<&'a [u8], FrseError> {
    let packed_len = reader.read_u32_le()? as usize;
    if packed_len != expected_packed {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block packed payload length mismatch",
        });
    }
    let raw_packed = reader.read_bytes(packed_len)?;
    Ok(raw_packed)
}

/// Reads the constant group id at `*offset` in `constant_raw` and advances past it, rejecting
/// the packed sentinel and ids outside the anchor table.
#[inline]
fn read_constant_id(
    constant_raw: &[u8],
    offset: &mut usize,
    shape: MiniBlockShape,
) -> Result<u32, FrseError> {
    let id_bytes = shape.id_bytes();
    let id = decode_le_id(&constant_raw[*offset..*offset + id_bytes]);
    *offset += id_bytes;
    if id == PACKED_GROUP || (id as usize) >= shape.id_count() {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block constant ID out of anchor bounds",
        });
    }
    Ok(id)
}

/// A group's packed payload offset as stored in the `u32` offset table.
fn packed_offset_u32(packed_offset: usize) -> Result<u32, FrseError> {
    u32::try_from(packed_offset).map_err(|_| FrseError::CorruptBlock {
        detail: "mini-block packed offset overflow",
    })
}

/// Add the anchor lengths of the `id_count_in_group` bit-packed ids in `group_slice` (a Packed
/// group, or a Sparse group's exceptions when `forbidden_base_id` holds its base id) to
/// `total_bytes`, rejecting out-of-range ids, an exception equal to the base id, non-zero padding
/// bits, and overflow, in row order.
fn sum_packed_slice_lengths(
    group_slice: &[u8],
    id_count_in_group: usize,
    shape: MiniBlockShape,
    forbidden_base_id: Option<usize>,
    mut total_bytes: u32,
    anchor_len: &mut impl FnMut(usize) -> Result<u32, FrseError>,
) -> Result<u32, FrseError> {
    const OVERFLOW: FrseError = FrseError::CorruptBlock {
        detail: "WholeDictionary total uncompressed length overflow",
    };
    let width = shape.width();
    let id_count = shape.id_count();
    let mask = bit_mask(shape.bit_width);
    if width == 8 {
        for &byte in group_slice {
            let id = usize::from(byte);
            if id >= id_count {
                return Err(FrseError::CorruptBlock {
                    detail: if forbidden_base_id.is_some() {
                        "mini-block sparse exception ID out of anchor bounds"
                    } else {
                        "mini-block packed ID out of anchor bounds"
                    },
                });
            }
            if forbidden_base_id == Some(id) {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical mini-block sparse exception equals base_id",
                });
            }
            total_bytes = total_bytes.checked_add(anchor_len(id)?).ok_or(OVERFLOW)?;
        }
        return Ok(total_bytes);
    }

    let trailing_bits = (id_count_in_group * width) & BYTE_BIT_MASK;
    if trailing_bits != 0
        && group_slice
            .last()
            .is_some_and(|&byte| (byte >> trailing_bits) != 0)
    {
        return Err(FrseError::CorruptBlock {
            detail: "mini-block packed group has non-zero padding bits",
        });
    }

    let mut unpacked = [0u32; MINI_BLOCK_ROWS];
    let target = &mut unpacked[..id_count_in_group];
    unpack_slice_lanes(group_slice, width, mask, target);
    let mut running = u64::from(total_bytes);
    for &raw_id in target.iter() {
        let id = raw_id as usize;
        if id >= id_count {
            return Err(FrseError::CorruptBlock {
                detail: if forbidden_base_id.is_some() {
                    "mini-block sparse exception ID out of anchor bounds"
                } else {
                    "mini-block packed ID out of anchor bounds"
                },
            });
        }
        if forbidden_base_id == Some(id) {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical mini-block sparse exception equals base_id",
            });
        }
        running += u64::from(anchor_len(id)?);
        if u32::try_from(running).is_err() {
            return Err(OVERFLOW);
        }
    }
    Ok(narrow(running))
}

#[inline]
fn unpack_slice_lanes(group_slice: &[u8], width: usize, mask: u32, target: &mut [u32]) {
    let mut padded = [0u8; MINI_BLOCK_ROWS * 4 + 8];
    padded[..group_slice.len()].copy_from_slice(group_slice);
    if width <= 12 {
        unpack_word_lanes::<4>(&padded, width, mask, target);
    } else if width <= 16 {
        unpack_word_lanes::<3>(&padded, width, mask, target);
    } else if width <= 28 {
        unpack_word_lanes::<2>(&padded, width, mask, target);
    } else {
        unpack_word_lanes::<1>(&padded, width, mask, target);
    }
}

/// Owned per-group tables of a [`MiniBlockIds`] under construction, shared by `encode` and
/// `read_wire_with`. `sparse_mask` stays empty unless some group is Sparse, and `offsets` stays
/// empty unless some group is Packed or Sparse.
struct GroupTablesBuilder {
    constant: Vec<u32>,
    sparse_mask: Vec<u64>,
    group_offsets: Vec<u32>,
    has_sparse: bool,
    has_offsets: bool,
}

impl GroupTablesBuilder {
    fn new(group_count: usize, has_sparse: bool, has_offsets: bool) -> Self {
        let capacity = |present: bool| if present { group_count } else { 0 };
        Self {
            constant: Vec::with_capacity(group_count),
            sparse_mask: Vec::with_capacity(capacity(has_sparse)),
            group_offsets: Vec::with_capacity(capacity(has_offsets)),
            has_sparse,
            has_offsets,
        }
    }

    fn push_constant(&mut self, id: u32) {
        assert_ne!(
            id, PACKED_GROUP,
            "the packed sentinel would read back as a Packed group"
        );
        self.constant.push(id);
        if self.has_sparse {
            self.sparse_mask.push(0);
        }
        if self.has_offsets {
            self.group_offsets.push(0);
        }
    }

    fn push_sparse(&mut self, base_id: u32, exception_mask: u64, offset: u32) {
        assert!(
            self.has_sparse,
            "a Sparse group needs the sparse mask table"
        );
        assert!(self.has_offsets, "a Sparse group needs the offset table");
        assert_ne!(
            exception_mask, 0,
            "a zero exception mask would read back as a Constant group"
        );
        assert_ne!(
            base_id, PACKED_GROUP,
            "the packed sentinel would read back as a Packed group"
        );
        self.constant.push(base_id);
        self.sparse_mask.push(exception_mask);
        self.group_offsets.push(offset);
    }

    fn push_packed(&mut self, offset: u32) {
        assert!(self.has_offsets, "a Packed group needs the offset table");
        self.constant.push(PACKED_GROUP);
        if self.has_sparse {
            self.sparse_mask.push(0);
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::wire::CountingSink;

    #[test]
    fn roundtrip_various_bit_widths_and_lengths() {
        for distinct in [1usize, 2, 16, 256, 300, 4096, 70_000] {
            for len in [0usize, 1, 63, 64, 65, 130, 200] {
                let mut ids = Vec::with_capacity(len);
                for row_index in 0..len {
                    let id = if (row_index / 64) % 2 == 0 {
                        narrow::<u32, _>(row_index % distinct)
                    } else {
                        narrow::<u32, _>(distinct - 1)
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
                for (row_index, &expected) in ids.iter().enumerate() {
                    assert_eq!(
                        decoded.get(row_index),
                        expected,
                        "mismatch at row {row_index}"
                    );
                }
            }
        }
    }

    fn build_mixed_sparse_ids(distinct: usize, len: usize) -> Vec<u32> {
        let mut ids = vec![0u32; len];
        for group_index in 0..len.div_ceil(64) {
            let start = group_index * 64;
            let end = (start + 64).min(len);
            let group_row_count = end - start;
            match group_index % 3 {
                0 => {
                    for (index, lane) in [2usize, 17, 61].into_iter().enumerate() {
                        if lane < group_row_count {
                            ids[start + lane] = narrow::<u32, _>(((index + 1) % distinct).max(1));
                        }
                    }
                }
                1 => {
                    let last_id = narrow::<u32, _>(distinct - 1);
                    ids[start..end].fill(last_id);
                    if group_row_count > 5 {
                        ids[start + 5] = 0;
                    }
                    if group_row_count > 40 {
                        ids[start + 40] = narrow::<u32, _>(distinct / 2);
                    }
                }
                _ if group_index == 2 => {
                    for (lane, slot) in ids[start..end].iter_mut().enumerate() {
                        *slot = narrow::<u32, _>((lane * 7 + 3) % distinct);
                    }
                }
                _ => ids[start..end].fill(narrow::<u32, _>(distinct / 3)),
            }
        }
        ids
    }

    /// Unpack every group of `decoded` by its kind and check it against `ids`.
    fn assert_groups_unpack_to(decoded: &MiniBlockIds, ids: &[u32]) {
        let mut buffer = [0u32; MINI_BLOCK_ROWS];
        for group_index in 0..decoded.group_count() {
            let start = group_index * MINI_BLOCK_ROWS;
            let group_row_count = (ids.len() - start).min(MINI_BLOCK_ROWS);
            let expected = &ids[start..start + group_row_count];
            match decoded.group_kind(group_index) {
                GroupKind::Constant(c) => {
                    assert!(expected.iter().all(|&id| id == c));
                }
                GroupKind::Packed => {
                    decoded.unpack_group(group_index, group_row_count, &mut buffer);
                    assert_eq!(&buffer[..group_row_count], expected);
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    decoded.unpack_sparse_group(
                        group_index,
                        group_row_count,
                        base_id,
                        exception_mask,
                        &mut buffer,
                    );
                    assert_eq!(&buffer[..group_row_count], expected);
                }
            }
        }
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
                let dense_wire_estimate =
                    1 + 4 + len.div_ceil(64).div_ceil(8) + 4 + (len * width) / 8;
                assert!(
                    wire.len() < dense_wire_estimate,
                    "sparse wire ({}) should beat dense ({}) for distinct={distinct}, len={len}",
                    wire.len(),
                    dense_wire_estimate
                );

                let mut reader = WireReader::new(&wire);
                let decoded = MiniBlockIds::read_wire(&mut reader, len, distinct).unwrap();
                assert!(reader.finish().is_ok());

                // Verify O(1) get(), unpack_sparse_group(), and sum_wire_lengths().
                for (row_index, &expected) in ids.iter().enumerate() {
                    assert_eq!(decoded.get(row_index), expected);
                }
                assert_groups_unpack_to(&decoded, &ids);
                let expected_sum: usize = ids.iter().map(|&id| (id as usize % 19) + 1).sum();
                let mut sum_reader = WireReader::new(&wire);
                let actual_sum =
                    MiniBlockIds::sum_wire_lengths(&mut sum_reader, len, distinct, |id| {
                        Ok(narrow((id % 19) + 1))
                    })
                    .unwrap();
                assert!(sum_reader.finish().is_ok());
                assert_eq!(actual_sum as usize, expected_sum);
            }
        }
    }

    #[test]
    fn rejects_non_canonical_sparse_wire_variants() {
        let err = |detail| Err(FrseError::CorruptBlock { detail });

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
        let mut bad_tag = valid_wire.clone();
        bad_tag[5] = 0x03;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad_tag), 64, 1000).map(|_| ()),
            err("mini-block kind table contains reserved tag 3")
        );

        // 2. Non-zero trailing padding bits in kind table.
        let mut bad_padding = valid_wire.clone();
        bad_padding[5] |= 0x04;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad_padding), 64, 1000).map(|_| ()),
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
        let mut bad_exception = valid_wire.clone();
        let packed_start = bad_exception.len() - 3; // 2 * 10 bits = 20 bits -> 3 bytes
        bad_exception[packed_start] = 0;
        bad_exception[packed_start + 1] &= !0x03; // first 10-bit exception -> 0 == base_id
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad_exception), 64, 1000).map(|_| ()),
            err("non-canonical mini-block sparse exception equals base_id")
        );
        assert_eq!(
            MiniBlockIds::sum_wire_lengths(&mut WireReader::new(&bad_exception), 64, 1000, |_| Ok(
                1
            ))
            .map(|_| ()),
            err("non-canonical mini-block sparse exception equals base_id")
        );

        // 5. Out-of-range lane bit in exception_mask on a partial tail group (count = 30).
        let mut tail_ids = vec![0u32; 30];
        tail_ids[1] = 5;
        let tail_mini = MiniBlockIds::encode(&tail_ids, 1000).unwrap();
        let mut tail_wire = Vec::new();
        tail_mini.write_wire(&mut tail_wire);
        assert_ne!(tail_wire[0] & SPARSE_MODE_FLAG, 0);
        // Set bit 63 in exception_mask (located at offset 6 + 2 = 8..16).
        tail_wire[15] |= 0x80;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&tail_wire), 30, 1000).map(|_| ()),
            err("mini-block sparse exc_mask has out-of-range lane bits")
        );
    }

    #[test]
    fn rejects_non_canonical_bit_width_and_oob_ids() {
        let bad_width = |detail| Err(FrseError::CorruptBlock { detail });

        assert_eq!(
            MiniBlockIds::read_wire(
                &mut WireReader::new(&[33, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]),
                1,
                10
            )
            .map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        let ids: Vec<u32> = (0..64).map(|index| index % 10).collect();
        let mut wire = Vec::new();
        MiniBlockIds::encode(&ids, 200)
            .unwrap()
            .write_wire(&mut wire);
        assert_eq!(wire[0], 8);
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&wire), 64, 300).map(|_| ()),
            bad_width("mini-block bit_width does not match the anchor count")
        );

        // Corrupt a packed 8-bit ID to exceed id_max (200).
        let mut bad_u8_wire = wire.clone();
        *bad_u8_wire.last_mut().unwrap() = 200;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad_u8_wire), 64, 200).map(|_| ()),
            bad_width("mini-block packed ID out of anchor bounds")
        );

        // The encoder asserts `id < distinct`, so corrupt a valid constant group's ID instead:
        // `bit_width (1) | group_count (4) | const bitmap (1) | const ID (1) | packed_len (4)`.
        let mut constant_wire = Vec::new();
        MiniBlockIds::encode(&[4u32; 64], 5)
            .unwrap()
            .write_wire(&mut constant_wire);
        assert_eq!(constant_wire[6], 4);
        constant_wire[6] = 5;
        assert_eq!(
            MiniBlockIds::read_wire(&mut WireReader::new(&constant_wire), 64, 5).map(|_| ()),
            bad_width("mini-block constant ID out of anchor bounds")
        );
    }

    #[test]
    fn rejects_truncated_before_reserving_large_group_vecs() {
        // 65,536 groups with 1-bit bitmap (8 KiB), but missing the constant IDs (64 KiB+ needed).
        let group_count = 65_536usize;
        let row_count = group_count * 64;
        let mut wire = Vec::with_capacity(5 + group_count / 8);
        wire.push(0u8); // bit_width = 0 (id_max = 1)
        wire.extend_from_slice(&narrow::<u32, _>(group_count).to_le_bytes());
        wire.resize(5 + group_count / 8, 0xFF); // all constant groups, zero bytes left
        let mut reader = WireReader::new(&wire);
        assert!(matches!(
            MiniBlockIds::read_wire(&mut reader, row_count, 1),
            Err(FrseError::Truncated { .. })
        ));
    }

    #[test]
    fn write_wire_counting_sink_and_unpack_widths_13_to_16() {
        use crate::util::wire::CountingSink;

        let mut sparse = vec![12u32; 64 * 5 + 30];
        for (i, s) in (0u32..).zip(&mut sparse[64..128]) {
            *s = (i * 7) % 1000;
        }
        sparse[131] = 900;
        sparse[179] = 444;
        sparse[64 * 5 + 7] = 555;
        let all_const = vec![3u32; 64 * 9 + 17];
        let all_packed: Vec<u32> = (0..(64 * 3 + 5) as u32).map(|i| i % 250).collect();
        for &(ids, id_count) in &[
            (&[][..], 1usize),
            (&all_const, 8),
            (&all_packed, 256),
            (&sparse, 1000),
        ] {
            let mini = MiniBlockIds::encode(ids, id_count).expect("encode");
            let (mut wire, mut counter) = (Vec::new(), CountingSink::default());
            mini.write_wire(&mut wire);
            mini.write_wire(&mut counter);
            assert_eq!(counter.written_bytes(), wire.len() as u64);
        }

        // Widths 13..=16 across full + partial tails (1..=64).
        for bw in 13u8..=16 {
            let (distinct, mask) = (1usize << bw, (1u32 << bw) - 1);
            for tail in [1usize, 2, 3, 4, 5, 7, 8, 15, 16, 31, 63, 64] {
                let total = MINI_BLOCK_ROWS + tail;
                let input: Vec<u32> = (0..total)
                    .map(|r| match r % 7 {
                        0 => 0,
                        1 => mask,
                        2 => 1u32 << (bw - 1),
                        _ => {
                            narrow::<u32, _>(r)
                                .wrapping_mul(2_654_435_761)
                                .wrapping_add(17)
                                & mask
                        }
                    })
                    .collect();
                let mini = MiniBlockIds::encode(&input, distinct).expect("encode");
                assert_eq!(mini.bit_width(), bw);
                let mut wire = Vec::new();
                mini.write_wire(&mut wire);
                let dec = MiniBlockIds::read_wire(&mut WireReader::new(&wire), total, distinct)
                    .expect("decode");
                let mut buf = [u32::MAX; MINI_BLOCK_ROWS];
                for inst in [&mini, &dec] {
                    for g in 0..inst.group_count() {
                        let c = group_row_count(total, g);
                        inst.unpack_group_ids(g, c, inst.group_kind(g), &mut buf);
                        assert_eq!(
                            &buf[..c],
                            &input[g * MINI_BLOCK_ROWS..g * MINI_BLOCK_ROWS + c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mini_block_constant_run_rle_roundtrip() {
        // 1. All-constant 65,536 rows -> RLE_GROUPS_FLAG, collapses to 13 bytes!
        let all_const = vec![3u32; 65_536];
        let mini = MiniBlockIds::encode(&all_const, 16).expect("encode");
        let mut wire = Vec::new();
        mini.write_wire(&mut wire);
        assert_ne!(wire[0] & RLE_GROUPS_FLAG, 0);
        assert_eq!(wire.len(), 13);
        let decoded =
            MiniBlockIds::read_wire(&mut WireReader::new(&wire), 65_536, 16).expect("read");
        assert_eq!(decoded.get(0), 3);
        assert_eq!(decoded.get(65_535), 3);
        let trusted = MiniBlockIds::read_wire_trusted(&mut WireReader::new(&wire), 65_536, 16)
            .expect("trusted");
        assert_eq!(trusted.get(12_345), 3);
        let summed =
            MiniBlockIds::sum_wire_lengths(&mut WireReader::new(&wire), 65_536, 16, |id| {
                Ok(narrow::<u32, _>(id) + 10)
            })
            .expect("sum");
        assert_eq!(summed, 65_536 * 13);

        // 2. Single constant group stays flat (tie goes to classic).
        let single = vec![2u32; 64];
        let single_mini = MiniBlockIds::encode(&single, 16).expect("encode");
        let mut single_wire = Vec::new();
        single_mini.write_wire(&mut single_wire);
        assert_eq!(single_wire[0] & RLE_GROUPS_FLAG, 0);

        // 3. Mixed constant runs + packed groups + sparse groups + partial final group.
        let total = 64 * 100 + 27;
        let mut mixed = vec![0u32; total];
        mixed[..64 * 40].fill(5);
        for (i, slot) in mixed[64 * 40..64 * 42].iter_mut().enumerate() {
            *slot = (narrow::<u32, _>(i) * 13) % 1000;
        }
        mixed[64 * 42..64 * 45].fill(7);
        for g in 42..45 {
            mixed[g * 64 + 3] = 888;
            mixed[g * 64 + 51] = 999;
        }
        mixed[64 * 45..].fill(11);

        let mixed_mini = MiniBlockIds::encode(&mixed, 1000).expect("encode");
        let mut mixed_wire = Vec::new();
        mixed_mini.write_wire(&mut mixed_wire);
        assert_ne!(mixed_wire[0] & RLE_GROUPS_FLAG, 0);
        assert_eq!(mixed_mini.wire_len(), mixed_wire.len());
        let dec =
            MiniBlockIds::read_wire(&mut WireReader::new(&mixed_wire), total, 1000).expect("read");
        assert_groups_unpack_to(&dec, &mixed);
        let expected_sum: u32 = mixed.iter().map(|&id| id + 1).sum();
        let got_sum =
            MiniBlockIds::sum_wire_lengths(&mut WireReader::new(&mixed_wire), total, 1000, |id| {
                Ok(narrow::<u32, _>(id) + 1)
            })
            .expect("sum");
        assert_eq!(got_sum, expected_sum);
    }

    #[test]
    fn mini_block_constant_run_rle_rejects_malformed() {
        let both_flags = [4 | SPARSE_MODE_FLAG | RLE_GROUPS_FLAG, 1, 0, 0, 0];
        assert!(matches!(
            MiniBlockIds::read_wire(&mut WireReader::new(&both_flags), 64, 16),
            Err(FrseError::CorruptBlock { .. })
        ));
        let bad_tag = [4 | RLE_GROUPS_FLAG, 10, 0, 0, 0, 0xC0];
        assert!(matches!(
            MiniBlockIds::read_wire(&mut WireReader::new(&bad_tag), 640, 16),
            Err(FrseError::CorruptBlock { .. })
        ));
        let over_run = [4 | RLE_GROUPS_FLAG, 10, 0, 0, 0, 10, 0, 0, 0, 0, 0];
        assert!(matches!(
            MiniBlockIds::read_wire(&mut WireReader::new(&over_run), 640, 16),
            Err(FrseError::CorruptBlock { .. })
        ));
        let adj_dup = [4 | RLE_GROUPS_FLAG, 10, 0, 0, 0, 4, 0, 4, 0, 0, 0, 0, 0];
        assert!(matches!(
            MiniBlockIds::read_wire(&mut WireReader::new(&adj_dup), 640, 16),
            Err(FrseError::CorruptBlock { .. })
        ));
        let oob_id = [4 | RLE_GROUPS_FLAG, 10, 0, 0, 0, 9, 16, 0, 0, 0, 0];
        assert!(matches!(
            MiniBlockIds::read_wire(&mut WireReader::new(&oob_id), 640, 16),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn unpack_group_u8_and_packed_u1_word_match_u32_across_widths_0_to_8() {
        for bw in 0u8..=8 {
            let distinct = if bw == 0 { 1usize } else { 1usize << bw };
            let mask = if bw == 0 { 0u32 } else { (1u32 << bw) - 1 };
            for tail in 1usize..=64 {
                let total = MINI_BLOCK_ROWS + tail;
                let input: Vec<u32> = (0..total)
                    .map(|r| {
                        if bw == 0 {
                            0
                        } else {
                            (narrow::<u32, _>(r).wrapping_mul(37).wrapping_add(5)) & mask
                        }
                    })
                    .collect();
                let mini = MiniBlockIds::encode(&input, distinct).expect("encode");
                assert_eq!(mini.bit_width(), bw);
                let mut u32_buf = [0u32; MINI_BLOCK_ROWS];
                let mut u8_buf = [0xAAu8; MINI_BLOCK_ROWS];
                for g in 0..mini.group_count() {
                    let count = group_row_count(total, g);
                    if matches!(mini.group_kind(g), GroupKind::Packed) {
                        mini.unpack_group(g, count, &mut u32_buf);
                        mini.unpack_group_u8(g, count, &mut u8_buf);
                        for lane in 0..count {
                            let expected = input[g * MINI_BLOCK_ROWS + lane];
                            assert_eq!(
                                u32_buf[lane], expected,
                                "unpack_group bw={bw} tail={tail} g={g} lane={lane}"
                            );
                            assert_eq!(
                                u32::from(u8_buf[lane]),
                                expected,
                                "unpack_group_u8 bw={bw} tail={tail} g={g} lane={lane}"
                            );
                        }
                        if bw == 1 {
                            let word = mini.packed_u1_word(g);
                            for (lane, &expected) in u32_buf.iter().enumerate().take(count) {
                                assert_eq!(
                                    ((word >> lane) & 1) as u32,
                                    expected,
                                    "packed_u1_word tail={tail} g={g} lane={lane}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
