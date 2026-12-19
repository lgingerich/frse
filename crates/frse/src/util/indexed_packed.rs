//! Zero-copy, directory-indexed 64-element FoR packed `u32` array (`IndexedPackedU32<'a>`).
//!
//! Wire layout for `count` unsigned 32-bit values:
//! - `count == 0`: 0 bytes.
//! - `count > 0`: 1-byte mode tag:
//!   - `mode = 0` (`Constant`): `[0, val_le_bytes[0..4]]` (5 bytes total). Every element equals
//!     `val`, `offset_at(r) = r * val`, `total_sum = count * val`.
//!   - `mode = 1` (`SingleGroup`, `1 <= count <= 64`): `[1]` + 1 canonical FoR group.
//!   - `mode = 2` (`Indexed`, `count > 64`): `[2]` + `G = ceil(count / 64)` directory entries of
//!     `(wire_byte_offset: u32 LE, cumulative_sum: u32 LE)` (8 B/group) + `G` consecutive
//!     canonical FoR groups.

use crate::errors::FrseError;
use crate::util::narrow;
use crate::util::wire::{
    PACKED_GROUP_SIZE, PackedLens, PackedValues, WireReader, parse_group, read_group_lane,
    unpack_group_checked, write_constant_packed_group, write_packed_group,
    write_packed_group_and_sum,
};

const MODE_CONSTANT: u8 = 0;
const MODE_SINGLE_GROUP: u8 = 1;
const MODE_INDEXED: u8 = 2;

const DIR_ENTRY_BYTES: usize = 8;

/// Write `count` identical `value` elements in canonical [`IndexedPackedU32`] constant wire format
/// into `out` in `O(1)` time and space.
pub(crate) fn write_indexed_packed_u32_constant(value: u32, count: usize, out: &mut Vec<u8>) {
    if count == 0 {
        return;
    }
    out.push(MODE_CONSTANT);
    out.extend_from_slice(&value.to_le_bytes());
}

/// Write `values` (`&[u32]` or [`PackedLens`]) in canonical [`IndexedPackedU32`]
/// wire format into `out`.
///
/// # Panics
/// Panics if the sum of `values` exceeds `u32::MAX` (in FRSE, block lengths and token counts are
/// bounded by `u32::MAX`).
pub(crate) fn write_indexed_packed<V: PackedValues + ?Sized>(values: &V, out: &mut Vec<u8>) {
    let count = values.count();
    if count == 0 {
        return;
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    let mut group_buf = [0u32; PACKED_GROUP_SIZE];
    let first_end = count.min(PACKED_GROUP_SIZE);
    let first_group = values.group(0..first_end, &mut group_buf);
    let first = first_group[0];
    if count <= PACKED_GROUP_SIZE {
        if first_group.iter().all(|&v| v == first) {
            write_indexed_packed_u32_constant(first, count, out);
        } else {
            out.push(MODE_SINGLE_GROUP);
            write_packed_group(first_group, out);
        }
        return;
    }
    let mut first_diff_group: Option<usize> = first_group.iter().any(|&v| v != first).then_some(0);
    if first_diff_group.is_none() {
        for g in 1..group_count {
            let start = g * PACKED_GROUP_SIZE;
            let end = (start + PACKED_GROUP_SIZE).min(count);
            if values
                .group(start..end, &mut group_buf)
                .iter()
                .any(|&v| v != first)
            {
                first_diff_group = Some(g);
                break;
            }
        }
    }
    let Some(diff_g) = first_diff_group else {
        write_indexed_packed_u32_constant(first, count, out);
        return;
    };
    out.push(MODE_INDEXED);
    let dir_start = out.len();
    out.resize(dir_start + group_count * DIR_ENTRY_BYTES, 0);
    let payload_start = out.len();
    let mut cumulative_sum = 0u32;
    let const_group_sum = u64::from(first) * (PACKED_GROUP_SIZE as u64);
    for group_index in 0..diff_g {
        let wire_offset = u32::try_from(out.len() - payload_start)
            .expect("indexed packed u32 payload fits in u32");
        let entry_pos = dir_start + group_index * DIR_ENTRY_BYTES;
        out[entry_pos..entry_pos + 4].copy_from_slice(&wire_offset.to_le_bytes());
        out[entry_pos + 4..entry_pos + 8].copy_from_slice(&cumulative_sum.to_le_bytes());
        write_constant_packed_group(first, out);
        cumulative_sum = u32::try_from(u64::from(cumulative_sum) + const_group_sum)
            .expect("indexed packed u32 cumulative sum fits in u32");
    }
    for group_index in diff_g..group_count {
        let start = group_index * PACKED_GROUP_SIZE;
        let end = (start + PACKED_GROUP_SIZE).min(count);
        let wire_offset = u32::try_from(out.len() - payload_start)
            .expect("indexed packed u32 payload fits in u32");
        let entry_pos = dir_start + group_index * DIR_ENTRY_BYTES;
        out[entry_pos..entry_pos + 4].copy_from_slice(&wire_offset.to_le_bytes());
        out[entry_pos + 4..entry_pos + 8].copy_from_slice(&cumulative_sum.to_le_bytes());
        let group = values.group(start..end, &mut group_buf);
        let group_sum = write_packed_group_and_sum(group, out);
        cumulative_sum = u32::try_from(u64::from(cumulative_sum) + group_sum)
            .expect("indexed packed u32 cumulative sum fits in u32");
    }
}

/// Write element lengths (`offsets[i + 1] - offsets[i]`) from a monotonic prefix-sum `offsets`
/// slice in canonical [`IndexedPackedU32`] wire format into `out`.
///
/// # Panics
/// Panics if `offsets` is empty or non-monotonic.
#[inline]
pub(crate) fn write_indexed_packed_u32_lens(offsets: &[u32], out: &mut Vec<u8>) {
    write_indexed_packed(&PackedLens::new(offsets), out);
}

/// Result of testing a 64-element FoR group's `[min_val, max_val]` bounds against an inclusive
/// `[min, max_incl]` range before unpacking its deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupRangeMatch {
    /// No element in this group can fall in `[min, max_incl]` (deltas were not unpacked).
    None,
    /// Every element in this group equals `value` and falls in `[min, max_incl]` (constant group;
    /// `out` was not written unless `unpack_if_all` was requested).
    AllConst(u32),
    /// Every element in this group falls in `[min, max_incl]` (deltas unpacked into `out` iff
    /// `unpack_if_all` was `true`).
    All,
    /// Group bounds overlap `[min, max_incl]`; `out[..group_len]` has been unpacked.
    Partial,
}

#[derive(Debug, Clone, Copy)]
enum IndexedMode<'a> {
    Empty,
    Constant(u32),
    SingleGroup(&'a [u8]),
    Indexed { dir: &'a [u8], payload: &'a [u8] },
}

/// Zero-copy borrowed view over an [`IndexedPackedU32`] wire section (`O(1)` open, `Copy`, zero
/// heap allocations).
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexedPackedU32<'a> {
    count: u32,
    mode: IndexedMode<'a>,
}

impl<'a> IndexedPackedU32<'a> {
    /// Open an [`IndexedPackedU32`] section in strict `O(1)` time, checking only the mode tag and
    /// directory bounds (for trusted or CRC-verified wire buffers).
    #[inline(always)]
    pub(crate) fn open_trusted(bytes: &'a [u8], count: u32) -> Result<Self, FrseError> {
        if count == 0 {
            if !bytes.is_empty() {
                return Err(FrseError::TrailingBytes {
                    remaining: bytes.len() as u64,
                });
            }
            return Ok(Self {
                count: 0,
                mode: IndexedMode::Empty,
            });
        }
        let Some(&tag) = bytes.first() else {
            return Err(FrseError::Truncated {
                expected: 1,
                actual: 0,
            });
        };
        let mode = match tag {
            MODE_CONSTANT => open_constant_mode(bytes)?,
            MODE_SINGLE_GROUP => open_single_group_mode(bytes, count)?,
            MODE_INDEXED => open_indexed_mode(bytes, count)?,
            other => {
                return Err(FrseError::InvalidTag {
                    field: "IndexedPackedU32",
                    tag: other,
                });
            }
        };
        Ok(Self { count, mode })
    }

    /// Validate an untrusted [`IndexedPackedU32`] section in `O(wire_bytes)` with zero heap
    /// allocations, returning `(view, total_sum)`.
    ///
    /// Checks monotonic `wire_byte_offset`, exact `cumulative_sum`, no `u32` sum overflow,
    /// `total_sum <= max_sum`, canonical FoR groups, and exact trailing consumption.
    pub(crate) fn validate(
        bytes: &'a [u8],
        count: u32,
        max_sum: u32,
    ) -> Result<(Self, u32), FrseError> {
        let view = Self::open_trusted(bytes, count)?;
        match view.mode {
            IndexedMode::Empty => Ok((view, 0)),
            IndexedMode::Constant(val) => {
                let sum_u64 = u64::from(count) * u64::from(val);
                let sum = u32::try_from(sum_u64).map_err(|_| FrseError::CorruptBlock {
                    detail: "indexed packed u32 constant sum overflow",
                })?;
                if sum > max_sum {
                    return Err(FrseError::LimitExceeded {
                        detail: "indexed packed u32 sum exceeds limit",
                    });
                }
                Ok((view, sum))
            }
            IndexedMode::SingleGroup(raw) => {
                let mut reader = WireReader::new(raw);
                let group = parse_group(&mut reader, count as usize, 1)?;
                reader.finish()?;
                if group.bit_width == 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "non-canonical indexed packed u32: constant array must use constant mode",
                    });
                }
                let mut buf = [0u32; PACKED_GROUP_SIZE];
                unpack_group_checked::<true>(group, count as usize, &mut buf)?;
                let mut total = 0u32;
                for &v in &buf[..count as usize] {
                    total = total.checked_add(v).ok_or(FrseError::CorruptBlock {
                        detail: "indexed packed u32 sum overflow",
                    })?;
                }
                if total > max_sum {
                    return Err(FrseError::LimitExceeded {
                        detail: "indexed packed u32 sum exceeds limit",
                    });
                }
                Ok((view, total))
            }
            IndexedMode::Indexed { dir, payload } => {
                let total = validate_indexed_groups(dir, payload, count as usize, max_sum)?;
                Ok((view, total))
            }
        }
    }

    /// Number of elements stored in this array.
    #[cfg(test)]
    #[inline(always)]
    #[must_use]
    pub(crate) const fn len(&self) -> u32 {
        self.count
    }

    /// Returns `true` iff `self.len() == 0`.
    #[cfg(test)]
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// If every element has the same constant value (`MODE_CONSTANT`), return it in `O(1)`.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn constant_value(&self) -> Option<u32> {
        match self.mode {
            IndexedMode::Constant(v) => Some(v),
            _ => None,
        }
    }

    /// Number of 64-element groups (`ceil(len / 64)`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn group_count(&self) -> usize {
        (self.count as usize).div_ceil(PACKED_GROUP_SIZE)
    }

    /// Exact cumulative sum of all elements strictly before group `group_index`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn group_cum(&self, group_index: usize) -> u32 {
        assert!(
            group_index < self.group_count(),
            "group_index must be < group_count"
        );
        match self.mode {
            IndexedMode::Empty => 0,
            IndexedMode::Constant(val) => narrow::<u32, _>(group_index * PACKED_GROUP_SIZE) * val,
            IndexedMode::SingleGroup(_) => 0,
            IndexedMode::Indexed { dir, .. } => read_dir_entry(dir, group_index).1,
        }
    }

    /// Unpack all elements of 64-element group `group_index` into `out[..group_len]` and return
    /// `group_len` (`1..=64`).
    #[inline]
    pub(crate) fn unpack_group(
        &self,
        group_index: usize,
        out: &mut [u32; PACKED_GROUP_SIZE],
    ) -> usize {
        let group_start = group_index * PACKED_GROUP_SIZE;
        assert!(
            group_start < self.count as usize,
            "group_index must be < group_count"
        );
        let group_len = (self.count as usize - group_start).min(PACKED_GROUP_SIZE);
        match self.mode {
            IndexedMode::Empty => 0,
            IndexedMode::Constant(val) => {
                out[..group_len].fill(val);
                group_len
            }
            IndexedMode::SingleGroup(raw) => {
                unpack_single_group_trusted(raw, group_len, out);
                group_len
            }
            IndexedMode::Indexed { dir, payload } => {
                let wire_offset = read_dir_entry(dir, group_index).0 as usize;
                unpack_single_group_trusted(&payload[wire_offset..], group_len, out);
                group_len
            }
        }
    }

    /// Check group `group_index`'s FoR `[value_min, value_max]` bounds against `[min, max_incl]`
    /// and unpack into `out[..group_len]` only when needed.
    ///
    /// When `unpack_if_all` is `false` (e.g. length-only filters), groups whose entire FoR range
    /// falls inside `[min, max_incl]` skip delta unpacking completely.
    #[inline]
    pub(crate) fn unpack_group_for_range(
        &self,
        group_index: usize,
        min: u32,
        max_incl: u32,
        unpack_if_all: bool,
        out: &mut [u32; PACKED_GROUP_SIZE],
    ) -> GroupRangeMatch {
        let group_start = group_index * PACKED_GROUP_SIZE;
        assert!(
            group_start < self.count as usize,
            "group_index must be < group_count"
        );
        let group_len = (self.count as usize - group_start).min(PACKED_GROUP_SIZE);
        match self.mode {
            IndexedMode::Empty => GroupRangeMatch::None,
            IndexedMode::Constant(val) => {
                if val >= min && val <= max_incl {
                    if unpack_if_all {
                        out[..group_len].fill(val);
                    }
                    GroupRangeMatch::AllConst(val)
                } else {
                    GroupRangeMatch::None
                }
            }
            IndexedMode::SingleGroup(raw) => unpack_single_group_for_range_trusted(
                raw,
                group_len,
                min,
                max_incl,
                unpack_if_all,
                out,
            ),
            IndexedMode::Indexed { dir, payload } => {
                let wire_offset = read_dir_entry(dir, group_index).0 as usize;
                unpack_single_group_for_range_trusted(
                    &payload[wire_offset..],
                    group_len,
                    min,
                    max_incl,
                    unpack_if_all,
                    out,
                )
            }
        }
    }

    /// Return the element at `index` (`index < self.len()`) in `O(1)` time without unpacking the
    /// full 64-element group.
    #[inline]
    #[must_use]
    pub(crate) fn value_at(&self, index: usize) -> u32 {
        assert!(index < self.count as usize, "index out of bounds");
        match self.mode {
            IndexedMode::Empty => unreachable!("index < 0 is impossible"),
            IndexedMode::Constant(val) => val,
            IndexedMode::SingleGroup(raw) => {
                let mut reader = WireReader::new(raw);
                let group = parse_group(&mut reader, self.count as usize, 1)
                    .expect("trusted or validated IndexedPackedU32 group header");
                read_group_lane(group, index)
            }
            IndexedMode::Indexed { dir, payload } => {
                let group_index = index / PACKED_GROUP_SIZE;
                let group_start = group_index * PACKED_GROUP_SIZE;
                let group_len = (self.count as usize - group_start).min(PACKED_GROUP_SIZE);
                let wire_offset = read_dir_entry(dir, group_index).0 as usize;
                let mut reader = WireReader::new(&payload[wire_offset..]);
                let group = parse_group(&mut reader, group_len, 1)
                    .expect("trusted or validated IndexedPackedU32 group header");
                read_group_lane(group, index & (PACKED_GROUP_SIZE - 1))
            }
        }
    }

    /// Return the cumulative sum of all elements strictly before `index` (`index <= self.len()`).
    #[inline]
    #[must_use]
    pub(crate) fn offset_at(&self, index: usize) -> u32 {
        assert!(index <= self.count as usize, "offset index out of bounds");
        if index == 0 {
            return 0;
        }
        if index == self.count as usize {
            return self.total_sum();
        }
        match self.mode {
            IndexedMode::Empty => 0,
            IndexedMode::Constant(val) => narrow::<u32, _>(index) * val,
            IndexedMode::SingleGroup(_) | IndexedMode::Indexed { .. } => {
                let group_index = index / PACKED_GROUP_SIZE;
                let lane = index % PACKED_GROUP_SIZE;
                let base = self.group_cum(group_index);
                if lane == 0 {
                    return base;
                }
                let mut buf = [0u32; PACKED_GROUP_SIZE];
                self.unpack_group(group_index, &mut buf);
                let partial: u32 = buf[..lane].iter().copied().sum();
                base + partial
            }
        }
    }

    /// Return `(offset, value)` at `index` (`index < self.len()`) in a single group unpack (or
    /// `O(1)` without unpacking when `index % 64 == 0`).
    #[inline]
    #[must_use]
    pub(crate) fn offset_and_len_at(&self, index: usize) -> (u32, u32) {
        assert!(index < self.count as usize, "index out of bounds");
        match self.mode {
            IndexedMode::Empty => unreachable!("index < 0 is impossible"),
            IndexedMode::Constant(val) => (narrow::<u32, _>(index) * val, val),
            IndexedMode::SingleGroup(_) | IndexedMode::Indexed { .. } => {
                let group_index = index / PACKED_GROUP_SIZE;
                let lane = index % PACKED_GROUP_SIZE;
                let base = self.group_cum(group_index);
                if lane == 0 {
                    return (base, self.value_at(index));
                }
                let mut buf = [0u32; PACKED_GROUP_SIZE];
                self.unpack_group(group_index, &mut buf);
                let partial: u32 = buf[..lane].iter().copied().sum();
                (base + partial, buf[lane])
            }
        }
    }

    /// Return the exact sum of all elements in `O(1)` time (unpacking at most the final group).
    #[inline]
    #[must_use]
    fn total_sum(&self) -> u32 {
        match self.mode {
            IndexedMode::Empty => 0,
            IndexedMode::Constant(val) => self.count * val,
            IndexedMode::SingleGroup(_) | IndexedMode::Indexed { .. } => {
                let last_group = self.group_count() - 1;
                let base = self.group_cum(last_group);
                let mut buf = [0u32; PACKED_GROUP_SIZE];
                let len = self.unpack_group(last_group, &mut buf);
                let tail: u32 = buf[..len].iter().copied().sum();
                base + tail
            }
        }
    }
}

#[inline(always)]
fn open_constant_mode<'a>(bytes: &'a [u8]) -> Result<IndexedMode<'a>, FrseError> {
    if bytes.len() < 5 {
        return Err(FrseError::Truncated {
            expected: 5,
            actual: bytes.len() as u64,
        });
    }
    if bytes.len() > 5 {
        return Err(FrseError::TrailingBytes {
            remaining: (bytes.len() - 5) as u64,
        });
    }
    Ok(IndexedMode::Constant(u32::from_le_bytes([
        bytes[1], bytes[2], bytes[3], bytes[4],
    ])))
}

#[inline(always)]
fn open_single_group_mode<'a>(bytes: &'a [u8], count: u32) -> Result<IndexedMode<'a>, FrseError> {
    if (count as usize) > PACKED_GROUP_SIZE {
        return Err(FrseError::CorruptBlock {
            detail: "indexed packed u32 single-group mode exceeds 64 elements",
        });
    }
    if bytes.len() < 2 {
        return Err(FrseError::Truncated {
            expected: 2,
            actual: bytes.len() as u64,
        });
    }
    Ok(IndexedMode::SingleGroup(&bytes[1..]))
}

#[inline(always)]
fn open_indexed_mode<'a>(bytes: &'a [u8], count: u32) -> Result<IndexedMode<'a>, FrseError> {
    if (count as usize) <= PACKED_GROUP_SIZE {
        return Err(FrseError::CorruptBlock {
            detail: "indexed packed u32 indexed mode requires more than 64 elements",
        });
    }
    let groups = (count as usize).div_ceil(PACKED_GROUP_SIZE);
    let payload_start = 1 + groups * DIR_ENTRY_BYTES;
    if bytes.len() < payload_start {
        return Err(FrseError::Truncated {
            expected: payload_start as u64,
            actual: bytes.len() as u64,
        });
    }
    Ok(IndexedMode::Indexed {
        dir: &bytes[1..payload_start],
        payload: &bytes[payload_start..],
    })
}

#[inline(always)]
fn read_dir_entry(dir: &[u8], group_index: usize) -> (u32, u32) {
    let off = group_index * DIR_ENTRY_BYTES;
    let entry = *dir[off..]
        .first_chunk::<DIR_ENTRY_BYTES>()
        .expect("validated group_index is within directory bounds");
    let wire_offset = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
    let cumulative_sum = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
    (wire_offset, cumulative_sum)
}

#[inline]
fn unpack_single_group_trusted(raw: &[u8], group_len: usize, out: &mut [u32; PACKED_GROUP_SIZE]) {
    let mut reader = WireReader::new(raw);
    let group = parse_group(&mut reader, group_len, 1)
        .expect("trusted or validated IndexedPackedU32 group header");
    unpack_group_checked::<false>(group, group_len, out)
        .expect("trusted or validated IndexedPackedU32 group payload");
}

#[inline]
fn unpack_single_group_for_range_trusted(
    raw: &[u8],
    group_len: usize,
    min: u32,
    max_incl: u32,
    unpack_if_all: bool,
    out: &mut [u32; PACKED_GROUP_SIZE],
) -> GroupRangeMatch {
    let mut reader = WireReader::new(raw);
    let group = parse_group(&mut reader, group_len, 1)
        .expect("trusted or validated IndexedPackedU32 group header");
    let min_val = group.value_min;
    if group.bit_width == 0 {
        return if min_val >= min && min_val <= max_incl {
            if unpack_if_all {
                out[..group_len].fill(min_val);
            }
            GroupRangeMatch::AllConst(min_val)
        } else {
            GroupRangeMatch::None
        };
    }
    let max_delta = if group.bit_width == 32 {
        u32::MAX
    } else {
        (1u32 << group.bit_width) - 1
    };
    // Every unpacked u32 value is bounded above by `u32::MAX`, so saturating at `u32::MAX` is an
    // exact sound upper bound on all elements in this FoR group.
    let max_val = min_val.saturating_add(max_delta);
    if min_val > max_incl || max_val < min {
        return GroupRangeMatch::None;
    }
    if min_val >= min && max_val <= max_incl {
        if unpack_if_all {
            unpack_group_checked::<false>(group, group_len, out)
                .expect("trusted or validated IndexedPackedU32 group payload");
        }
        return GroupRangeMatch::All;
    }
    unpack_group_checked::<false>(group, group_len, out)
        .expect("trusted or validated IndexedPackedU32 group payload");
    GroupRangeMatch::Partial
}

fn validate_indexed_groups(
    dir: &[u8],
    payload: &[u8],
    count: usize,
    max_sum: u32,
) -> Result<u32, FrseError> {
    let groups = count.div_ceil(PACKED_GROUP_SIZE);
    let mut reader = WireReader::new(payload);
    let mut running_sum = 0u32;
    let mut buf = [0u32; PACKED_GROUP_SIZE];
    let mut first_const: Option<u32> = None;
    let mut all_equal = true;
    for group_index in 0..groups {
        let (wire_offset, dir_cum) = read_dir_entry(dir, group_index);
        if wire_offset as usize != reader.position() {
            return Err(FrseError::CorruptBlock {
                detail: "indexed packed u32 directory wire offset mismatch",
            });
        }
        if dir_cum != running_sum {
            return Err(FrseError::CorruptBlock {
                detail: "indexed packed u32 directory cumulative sum mismatch",
            });
        }
        let group_start = group_index * PACKED_GROUP_SIZE;
        let group_len = (count - group_start).min(PACKED_GROUP_SIZE);
        let group = parse_group(&mut reader, group_len, 1)?;
        if all_equal {
            if group.bit_width != 0 {
                all_equal = false;
            } else if let Some(expected) = first_const {
                if group.value_min != expected {
                    all_equal = false;
                }
            } else {
                first_const = Some(group.value_min);
            }
        }
        unpack_group_checked::<true>(group, group_len, &mut buf)?;
        let group_sum: u64 = buf[..group_len].iter().map(|&v| u64::from(v)).sum();
        running_sum = u32::try_from(u64::from(running_sum) + group_sum).map_err(|_| {
            FrseError::CorruptBlock {
                detail: "indexed packed u32 sum overflow",
            }
        })?;
        if running_sum > max_sum {
            return Err(FrseError::LimitExceeded {
                detail: "indexed packed u32 sum exceeds limit",
            });
        }
    }
    reader.finish()?;
    if all_equal {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical indexed packed u32: constant array must use constant mode",
        });
    }
    Ok(running_sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_roundtrip(values: &[u32]) {
        let mut wire = Vec::new();
        write_indexed_packed(values, &mut wire);

        let count = u32::try_from(values.len()).expect("test length fits u32");
        let expected_sum: u32 = values.iter().copied().sum();

        let (validated, sum) =
            IndexedPackedU32::validate(&wire, count, u32::MAX).expect("validate");
        assert_eq!(sum, expected_sum);
        let trusted = IndexedPackedU32::open_trusted(&wire, count).expect("open_trusted");

        for view in [validated, trusted] {
            assert_eq!(view.len(), count);
            assert_eq!(view.is_empty(), values.is_empty());
            assert_eq!(view.group_count(), values.len().div_ceil(PACKED_GROUP_SIZE));
            assert_eq!(view.total_sum(), expected_sum);

            let mut running = 0u32;
            for (idx, &expected) in values.iter().enumerate() {
                assert_eq!(view.value_at(idx), expected, "value_at({idx})");
                assert_eq!(view.offset_at(idx), running, "offset_at({idx})");
                assert_eq!(
                    view.offset_and_len_at(idx),
                    (running, expected),
                    "offset_and_len_at({idx})"
                );
                running += expected;
            }
            assert_eq!(view.offset_at(values.len()), expected_sum);

            let mut group_buf = [0u32; PACKED_GROUP_SIZE];
            let mut group_running = 0u32;
            for (g, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
                assert_eq!(view.group_cum(g), group_running);
                let len = view.unpack_group(g, &mut group_buf);
                assert_eq!(&group_buf[..len], chunk);
                group_running += chunk.iter().copied().sum::<u32>();
            }
        }

        // Also verify write_indexed_packed_u32_lens produces byte-identical wire output.
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(100u32); // non-zero base offset
        for &v in values {
            offsets.push(offsets.last().expect("non-empty") + v);
        }
        let mut lens_wire = Vec::new();
        write_indexed_packed_u32_lens(&offsets, &mut lens_wire);
        assert_eq!(lens_wire, wire);
    }

    #[test]
    fn empty_single_boundary_and_large_roundtrips() {
        verify_roundtrip(&[]);
        verify_roundtrip(&[0]);
        verify_roundtrip(&[42]);
        verify_roundtrip(&[0, 1, 2, 3, 255, 256, 65_535, 65_536]);

        // 64 elements (SingleGroup).
        let v64: Vec<u32> = (0u32..64).map(|i| i * 3).collect();
        verify_roundtrip(&v64);

        // 65 elements (Indexed, 2 groups, partial last group).
        let v65: Vec<u32> = (0u32..65).map(|i| (i * 17) % 500).collect();
        verify_roundtrip(&v65);

        // 1024 elements (Indexed, 16 full groups with mixed constant, sparse, dense).
        let mut v1024 = vec![10u32; 1024];
        for (i, slot) in v1024.iter_mut().enumerate().take(128).skip(64) {
            *slot = 1000 + (narrow::<u32, _>(i) % 13);
        }
        v1024[130] = 50_000;
        v1024[180] = 75_000;
        for (i, slot) in v1024.iter_mut().enumerate().take(576).skip(512) {
            *slot = (narrow::<u32, _>(i) * 997) % 100_000;
        }
        verify_roundtrip(&v1024);
    }

    #[test]
    fn constant_run_is_exactly_5_bytes() {
        for count in [1usize, 64, 65, 1024, 65_536] {
            let values = vec![66u32; count];
            let mut wire = Vec::new();
            write_indexed_packed(values.as_slice(), &mut wire);
            assert_eq!(wire.len(), 5, "constant run of {count} must be 5 bytes");
            assert_eq!(wire[0], MODE_CONSTANT);
            verify_roundtrip(&values);
        }
    }

    #[test]
    fn untrusted_rejects_corrupt_constant_and_mode_headers() {
        assert!(matches!(
            IndexedPackedU32::validate(&[0], 0, u32::MAX),
            Err(FrseError::TrailingBytes { remaining: 1 })
        ));

        let mut const_wire = Vec::new();
        write_indexed_packed([7u32; 100].as_slice(), &mut const_wire);
        const_wire.push(0);
        assert!(matches!(
            IndexedPackedU32::validate(&const_wire, 100, u32::MAX),
            Err(FrseError::TrailingBytes { remaining: 1 })
        ));

        let mut overflow_const = Vec::new();
        write_indexed_packed([u32::MAX; 2].as_slice(), &mut overflow_const);
        assert!(matches!(
            IndexedPackedU32::validate(&overflow_const, 2, u32::MAX),
            Err(FrseError::CorruptBlock { .. })
        ));

        let mut ok_const = Vec::new();
        write_indexed_packed([10u32; 10].as_slice(), &mut ok_const);
        assert!(matches!(
            IndexedPackedU32::validate(&ok_const, 10, 99),
            Err(FrseError::LimitExceeded { .. })
        ));

        assert!(matches!(
            IndexedPackedU32::open_trusted(&[9, 0, 0, 0, 0], 10),
            Err(FrseError::InvalidTag {
                field: "IndexedPackedU32",
                tag: 9
            })
        ));
        assert!(matches!(
            IndexedPackedU32::open_trusted(&[MODE_SINGLE_GROUP, 0], 65),
            Err(FrseError::CorruptBlock { .. })
        ));
        assert!(matches!(
            IndexedPackedU32::open_trusted(&[MODE_INDEXED, 0, 0, 0, 0, 0, 0, 0, 0], 64),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn untrusted_rejects_corrupt_indexed_directory_and_trailing_bytes() {
        let values: Vec<u32> = (0u32..130).map(|i| i + 1).collect();
        let mut wire = Vec::new();
        write_indexed_packed(values.as_slice(), &mut wire);

        let mut bad_cum = wire.clone();
        bad_cum[1 + 8 + 4] ^= 1;
        assert!(matches!(
            IndexedPackedU32::validate(&bad_cum, 130, u32::MAX),
            Err(FrseError::CorruptBlock {
                detail: "indexed packed u32 directory cumulative sum mismatch"
            })
        ));

        let mut bad_off = wire.clone();
        bad_off[1 + 8..1 + 12].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            IndexedPackedU32::validate(&bad_off, 130, u32::MAX),
            Err(FrseError::CorruptBlock {
                detail: "indexed packed u32 directory wire offset mismatch"
            })
        ));

        let mut trailing = wire.clone();
        trailing.push(0xAA);
        assert!(matches!(
            IndexedPackedU32::validate(&trailing, 130, u32::MAX),
            Err(FrseError::TrailingBytes { remaining: 1 })
        ));
    }

    #[test]
    fn untrusted_rejects_constant_arrays_encoded_as_single_group_or_indexed() {
        // MODE_SINGLE_GROUP carrying a constant group (bit_width == 0, min == 7) for 4 elements.
        let non_canon_single = [MODE_SINGLE_GROUP, 0x40, 7];
        assert!(matches!(
            IndexedPackedU32::validate(&non_canon_single, 4, u32::MAX),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical indexed packed u32: constant array must use constant mode"
            })
        ));

        // MODE_INDEXED carrying 2 constant groups both equal to 7 for 65 elements.
        let mut non_canon_indexed = Vec::new();
        non_canon_indexed.push(MODE_INDEXED);
        // Group 0 dir: wire_offset = 0, cum = 0.
        non_canon_indexed.extend_from_slice(&0u32.to_le_bytes());
        non_canon_indexed.extend_from_slice(&0u32.to_le_bytes());
        // Group 1 dir: wire_offset = 2, cum = 64 * 7 = 448.
        non_canon_indexed.extend_from_slice(&2u32.to_le_bytes());
        non_canon_indexed.extend_from_slice(&(64u32 * 7).to_le_bytes());
        // Payloads: two constant groups of value 7 (`[0x40, 7]`).
        non_canon_indexed.extend_from_slice(&[0x40, 7, 0x40, 7]);
        assert!(matches!(
            IndexedPackedU32::validate(&non_canon_indexed, 65, u32::MAX),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical indexed packed u32: constant array must use constant mode"
            })
        ));

        // By contrast, MODE_INDEXED with two *distinct* constant groups (7 and 8) is canonical!
        let mut distinct_consts = non_canon_indexed;
        *distinct_consts.last_mut().expect("non-empty") = 8;
        let (_, sum) =
            IndexedPackedU32::validate(&distinct_consts, 65, u32::MAX).expect("valid indexed");
        assert_eq!(sum, 64 * 7 + 8);
    }

    #[test]
    fn unpack_group_for_range_matches_reference_across_modes_and_bounds() {
        // Build an Indexed array with:
        // - group 0: constant 10 (bit_width == 0)
        // - group 1: narrow FoR [100..=115] (bit_width == 4)
        // - group 2: wide FoR including 0 and u32::MAX / 2 (bit_width == 31)
        // - group 3: partial tail of 5 elements [20..=24]
        let mut values = Vec::with_capacity(197);
        values.extend(std::iter::repeat_n(10u32, 64));
        values.extend((0u32..64).map(|i| 100 + (i % 16)));
        values.extend((0u32..64).map(|i| if i == 17 { 1 << 30 } else { i }));
        values.extend(20u32..25);

        let mut wire = Vec::new();
        write_indexed_packed(values.as_slice(), &mut wire);
        let count = u32::try_from(values.len()).expect("fits u32");
        let view = IndexedPackedU32::open_trusted(&wire, count).expect("open");

        let ranges = [
            (0u32, 0u32),
            (10, 10),
            (9, 9),
            (11, 99),
            (100, 115),
            (105, 110),
            (20, 24),
            (25, u32::MAX),
            (0, u32::MAX),
            (1 << 30, u32::MAX),
        ];

        for (min, max_incl) in ranges {
            for unpack_if_all in [false, true] {
                for (g, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
                    let mut buf = [0xDEAD_BEEFu32; PACKED_GROUP_SIZE];
                    let res =
                        view.unpack_group_for_range(g, min, max_incl, unpack_if_all, &mut buf);
                    let any_match = chunk.iter().any(|&v| v >= min && v <= max_incl);
                    let all_match = chunk.iter().all(|&v| v >= min && v <= max_incl);
                    match res {
                        GroupRangeMatch::None => assert!(!any_match, "g={g} [{min},{max_incl}]"),
                        GroupRangeMatch::AllConst(v) => {
                            assert!(all_match && chunk.iter().all(|&x| x == v));
                            if unpack_if_all {
                                assert_eq!(&buf[..chunk.len()], chunk);
                            }
                        }
                        GroupRangeMatch::All => {
                            assert!(all_match, "g={g} [{min},{max_incl}]");
                            if unpack_if_all {
                                assert_eq!(&buf[..chunk.len()], chunk);
                            }
                        }
                        GroupRangeMatch::Partial => {
                            assert_eq!(&buf[..chunk.len()], chunk);
                        }
                    }
                }
            }
        }

        // Also check Constant mode directly.
        let mut const_wire = Vec::new();
        write_indexed_packed([42u32; 100].as_slice(), &mut const_wire);
        let cview = IndexedPackedU32::open_trusted(&const_wire, 100).expect("open const");
        let mut buf = [0u32; PACKED_GROUP_SIZE];
        assert_eq!(
            cview.unpack_group_for_range(0, 42, 42, false, &mut buf),
            GroupRangeMatch::AllConst(42)
        );
        assert_eq!(
            cview.unpack_group_for_range(0, 43, 100, false, &mut buf),
            GroupRangeMatch::None
        );
    }
}
