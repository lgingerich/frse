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
    PACKED_GROUP_SIZE, PackedWidth, WireReader, parse_group, unpack_group_checked,
    write_packed_group,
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

/// Write `values` in canonical [`IndexedPackedU32`] wire format into `out`.
///
/// # Panics
/// Panics if the sum of `values` exceeds `u32::MAX` (in FRSE, block lengths and token counts are
/// bounded by `u32::MAX`).
#[cfg(test)]
pub(crate) fn write_indexed_packed_u32(values: &[u32], out: &mut Vec<u8>) {
    let count = values.len();
    if count == 0 {
        return;
    }
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        out.push(MODE_CONSTANT);
        out.extend_from_slice(&first.to_le_bytes());
        return;
    }
    if count <= PACKED_GROUP_SIZE {
        out.push(MODE_SINGLE_GROUP);
        write_packed_group(values, out);
        return;
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    out.push(MODE_INDEXED);
    let dir_start = out.len();
    out.resize(dir_start + group_count * DIR_ENTRY_BYTES, 0);
    let payload_start = out.len();
    let mut cumulative_sum = 0u32;
    for (group_index, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
        let wire_offset = u32::try_from(out.len() - payload_start)
            .expect("indexed packed u32 payload fits in u32");
        let entry_pos = dir_start + group_index * DIR_ENTRY_BYTES;
        out[entry_pos..entry_pos + 4].copy_from_slice(&wire_offset.to_le_bytes());
        out[entry_pos + 4..entry_pos + 8].copy_from_slice(&cumulative_sum.to_le_bytes());
        write_packed_group(chunk, out);
        for &v in chunk {
            cumulative_sum = cumulative_sum
                .checked_add(v)
                .expect("indexed packed u32 cumulative sum fits in u32");
        }
    }
}

/// Write `u16` `values` in canonical [`IndexedPackedU32`] wire format into `out` without widening
/// the full input slice into a `Vec<u32>`.
///
/// # Panics
/// Panics if the sum of `values` exceeds `u32::MAX`.
pub(crate) fn write_indexed_packed_u16(values: &[u16], out: &mut Vec<u8>) {
    let count = values.len();
    if count == 0 {
        return;
    }
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        out.push(MODE_CONSTANT);
        out.extend_from_slice(&u32::from(first).to_le_bytes());
        return;
    }
    let mut group_buf = [0u32; PACKED_GROUP_SIZE];
    if count <= PACKED_GROUP_SIZE {
        for (dst, &v) in group_buf[..count].iter_mut().zip(values) {
            *dst = u32::from(v);
        }
        out.push(MODE_SINGLE_GROUP);
        write_packed_group(&group_buf[..count], out);
        return;
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    out.push(MODE_INDEXED);
    let dir_start = out.len();
    out.resize(dir_start + group_count * DIR_ENTRY_BYTES, 0);
    let payload_start = out.len();
    let mut cumulative_sum = 0u32;
    for (group_index, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
        let wire_offset = u32::try_from(out.len() - payload_start)
            .expect("indexed packed u32 payload fits in u32");
        let entry_pos = dir_start + group_index * DIR_ENTRY_BYTES;
        out[entry_pos..entry_pos + 4].copy_from_slice(&wire_offset.to_le_bytes());
        out[entry_pos + 4..entry_pos + 8].copy_from_slice(&cumulative_sum.to_le_bytes());
        for (dst, &v) in group_buf[..chunk.len()].iter_mut().zip(chunk) {
            let widened = u32::from(v);
            *dst = widened;
            cumulative_sum = cumulative_sum
                .checked_add(widened)
                .expect("indexed packed u32 cumulative sum fits in u32");
        }
        write_packed_group(&group_buf[..chunk.len()], out);
    }
}

/// Write element lengths (`offsets[i + 1] - offsets[i]`) from a monotonic prefix-sum `offsets`
/// slice in canonical [`IndexedPackedU32`] wire format into `out`.
///
/// # Panics
/// Panics if `offsets` is empty or non-monotonic.
pub(crate) fn write_indexed_packed_u32_lens(offsets: &[u32], out: &mut Vec<u8>) {
    assert!(
        !offsets.is_empty(),
        "prefix-sum offsets must contain at least offsets[0]"
    );
    let count = offsets.len() - 1;
    if count == 0 {
        return;
    }
    let first_len = offsets[1]
        .checked_sub(offsets[0])
        .expect("prefix-sum offsets must be monotonic");
    let mut all_equal = true;
    for pair in offsets[1..].windows(2) {
        let len = pair[1]
            .checked_sub(pair[0])
            .expect("prefix-sum offsets must be monotonic");
        if len != first_len {
            all_equal = false;
            break;
        }
    }
    if all_equal {
        out.push(MODE_CONSTANT);
        out.extend_from_slice(&first_len.to_le_bytes());
        return;
    }
    let mut group_buf = [0u32; PACKED_GROUP_SIZE];
    if count <= PACKED_GROUP_SIZE {
        for (dst, pair) in group_buf[..count].iter_mut().zip(offsets.windows(2)) {
            *dst = pair[1] - pair[0];
        }
        out.push(MODE_SINGLE_GROUP);
        write_packed_group(&group_buf[..count], out);
        return;
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    out.push(MODE_INDEXED);
    let dir_start = out.len();
    out.resize(dir_start + group_count * DIR_ENTRY_BYTES, 0);
    let payload_start = out.len();
    let base_offset = offsets[0];
    for group_index in 0..group_count {
        let start = group_index * PACKED_GROUP_SIZE;
        let end = (start + PACKED_GROUP_SIZE).min(count);
        let group_len = end - start;
        let wire_offset = u32::try_from(out.len() - payload_start)
            .expect("indexed packed u32 payload fits in u32");
        let cumulative_sum = offsets[start] - base_offset;
        let entry_pos = dir_start + group_index * DIR_ENTRY_BYTES;
        out[entry_pos..entry_pos + 4].copy_from_slice(&wire_offset.to_le_bytes());
        out[entry_pos + 4..entry_pos + 8].copy_from_slice(&cumulative_sum.to_le_bytes());
        for (dst, pair) in group_buf[..group_len]
            .iter_mut()
            .zip(offsets[start..=end].windows(2))
        {
            *dst = pair[1]
                .checked_sub(pair[0])
                .expect("prefix-sum offsets must be monotonic");
        }
        write_packed_group(&group_buf[..group_len], out);
    }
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
                let group = parse_group(&mut reader, count as usize, 1, PackedWidth::U32)?;
                reader.finish()?;
                let mut buf = [0u32; PACKED_GROUP_SIZE];
                unpack_group_checked(group, count as usize, PackedWidth::U32, &mut buf)?;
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

    /// Return the element at `index` (`index < self.len()`) in `O(1)` time.
    #[inline]
    #[must_use]
    pub(crate) fn value_at(&self, index: usize) -> u32 {
        assert!(index < self.count as usize, "index out of bounds");
        match self.mode {
            IndexedMode::Empty => unreachable!("index < 0 is impossible"),
            IndexedMode::Constant(val) => val,
            IndexedMode::SingleGroup(_) | IndexedMode::Indexed { .. } => {
                let mut buf = [0u32; PACKED_GROUP_SIZE];
                self.unpack_group(index / PACKED_GROUP_SIZE, &mut buf);
                buf[index % PACKED_GROUP_SIZE]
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

    /// Return the exact sum of all elements in `O(1)` time (unpacking at most the final group).
    #[inline]
    #[must_use]
    pub(crate) fn total_sum(&self) -> u32 {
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
    let wire_offset = u32::from_le_bytes([dir[off], dir[off + 1], dir[off + 2], dir[off + 3]]);
    let cumulative_sum =
        u32::from_le_bytes([dir[off + 4], dir[off + 5], dir[off + 6], dir[off + 7]]);
    (wire_offset, cumulative_sum)
}

#[inline]
fn unpack_single_group_trusted(raw: &[u8], group_len: usize, out: &mut [u32; PACKED_GROUP_SIZE]) {
    let mut reader = WireReader::new(raw);
    let group = parse_group(&mut reader, group_len, 1, PackedWidth::U32)
        .expect("trusted or validated IndexedPackedU32 group header");
    unpack_group_checked(group, group_len, PackedWidth::U32, out)
        .expect("trusted or validated IndexedPackedU32 group payload");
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
        let group = parse_group(&mut reader, group_len, 1, PackedWidth::U32)?;
        unpack_group_checked(group, group_len, PackedWidth::U32, &mut buf)?;
        for &v in &buf[..group_len] {
            running_sum = running_sum.checked_add(v).ok_or(FrseError::CorruptBlock {
                detail: "indexed packed u32 sum overflow",
            })?;
        }
        if running_sum > max_sum {
            return Err(FrseError::LimitExceeded {
                detail: "indexed packed u32 sum exceeds limit",
            });
        }
    }
    reader.finish()?;
    Ok(running_sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_roundtrip(values: &[u32]) {
        let mut wire = Vec::new();
        write_indexed_packed_u32(values, &mut wire);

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

        // When all values fit in u16, verify write_indexed_packed_u16 is byte-identical.
        if values.iter().all(|&v| v <= u32::from(u16::MAX)) {
            let u16_values: Vec<u16> = values.iter().map(|&v| narrow(v)).collect();
            let mut u16_wire = Vec::new();
            write_indexed_packed_u16(&u16_values, &mut u16_wire);
            assert_eq!(u16_wire, wire);
        }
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
            write_indexed_packed_u32(&values, &mut wire);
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
        write_indexed_packed_u32(&[7u32; 100], &mut const_wire);
        const_wire.push(0);
        assert!(matches!(
            IndexedPackedU32::validate(&const_wire, 100, u32::MAX),
            Err(FrseError::TrailingBytes { remaining: 1 })
        ));

        let mut overflow_const = Vec::new();
        write_indexed_packed_u32(&[u32::MAX; 2], &mut overflow_const);
        assert!(matches!(
            IndexedPackedU32::validate(&overflow_const, 2, u32::MAX),
            Err(FrseError::CorruptBlock { .. })
        ));

        let mut ok_const = Vec::new();
        write_indexed_packed_u32(&[10u32; 10], &mut ok_const);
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
        write_indexed_packed_u32(&values, &mut wire);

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
}
