//! Checked wire-format reader, single-source-of-truth writer sink, and 64-element FOR mini-block
//! packed integer primitive (`PackedU32` / `PackedU16`).
//!
//! All untrusted deserialization flows through [`WireReader`], which uses checked arithmetic
//! and validates slice bounds *before* allocating memory so malformed inputs always return a
//! typed [`CodecError`] rather than panicking or causing unbounded allocations.
//!
//! All serialization flows through [`WireSink`], implemented by both `Vec<u8>` and
//! [`CountingSink`], so exact wire-size accounting can never drift from `to_bytes()`.

use std::ops::RangeInclusive;
use std::sync::OnceLock;

use crate::errors::CodecError;
use crate::util::bitmap::{BYTE_BIT_MASK, BYTE_SHIFT};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Number of integers per packed FOR mini-block group (`64`, matching `MINI_BLOCK_ROWS` and
/// `BITMAP_WORD_BITS`).
pub(crate) const PACKED_GROUP_SIZE: usize = 64;

/// Byte length of the `payload_len: u32 LE` header that precedes the groups of a packed array
/// holding more than [`PACKED_GROUP_SIZE`] values.
const PACKED_PAYLOAD_LEN_BYTES: usize = size_of::<u32>();

/// Byte sink shared by `to_bytes()` (`Vec<u8>`) and exact byte counting ([`CountingSink`]).
pub(crate) trait WireSink {
    fn push_byte(&mut self, byte: u8);
    fn extend_bytes(&mut self, slice: &[u8]);

    /// Total bytes written (or counted) so far; writers use it to assert their exact sizes.
    fn written_bytes(&self) -> u64;

    /// Returns `true` if this sink only counts serialized bytes and ignores byte contents.
    #[inline]
    fn is_counting(&self) -> bool {
        false
    }

    /// Advance a counting sink by `len` bytes without materializing the payload.
    ///
    /// # Panics
    ///
    /// Panics on a sink that materializes bytes: callers must check [`Self::is_counting`] first,
    /// or the written bytes would drift from the counted size.
    #[inline]
    fn skip_bytes(&mut self, _len: usize) {
        assert!(
            self.is_counting(),
            "skip_bytes is only valid on a counting sink; callers check is_counting() first"
        );
    }

    #[inline]
    fn write_u16_le(&mut self, value: u16) {
        self.extend_bytes(&value.to_le_bytes());
    }

    #[inline]
    fn write_u32_le(&mut self, value: u32) {
        self.extend_bytes(&value.to_le_bytes());
    }

    #[inline]
    fn write_u64_le(&mut self, value: u64) {
        self.extend_bytes(&value.to_le_bytes());
    }

    #[inline]
    fn write_u128_le(&mut self, value: u128) {
        self.extend_bytes(&value.to_le_bytes());
    }
}

impl WireSink for Vec<u8> {
    #[inline]
    fn push_byte(&mut self, byte: u8) {
        self.push(byte);
    }

    #[inline]
    fn extend_bytes(&mut self, slice: &[u8]) {
        self.extend_from_slice(slice);
    }

    #[inline]
    fn written_bytes(&self) -> u64 {
        self.len() as u64
    }
}

/// Zero-allocation [`WireSink`] that counts exact serialized wire bytes.
#[derive(Default)]
pub(crate) struct CountingSink {
    bytes_count: u64,
}

impl WireSink for CountingSink {
    #[inline]
    fn push_byte(&mut self, _byte: u8) {
        self.bytes_count += 1;
    }

    #[inline]
    fn extend_bytes(&mut self, slice: &[u8]) {
        self.bytes_count += slice.len() as u64;
    }

    #[inline]
    fn written_bytes(&self) -> u64 {
        self.bytes_count
    }

    #[inline]
    fn is_counting(&self) -> bool {
        true
    }

    #[inline]
    fn skip_bytes(&mut self, len: usize) {
        self.bytes_count += len as u64;
    }
}

/// Bounds-checked cursor over a serialized byte buffer.
pub(crate) struct WireReader<'a> {
    bytes: &'a [u8],
    /// Byte offset of the cursor; a whole block's wire bytes can exceed 4 GiB.
    offset: u64,
}

impl<'a> WireReader<'a> {
    #[inline]
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    #[inline]
    pub(crate) fn position(&self) -> usize {
        u64_to_usize(self.offset)
    }

    #[inline]
    pub(crate) fn slice_from(&self, start: usize) -> &'a [u8] {
        &self.bytes[start..self.position()]
    }

    #[inline]
    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len() - self.position()
    }

    /// Verify that at least `len` bytes remain without advancing the cursor.
    #[inline]
    pub(crate) fn ensure_remaining(&self, len: usize) -> Result<(), CodecError> {
        let Some(end) = self.position().checked_add(len) else {
            return Err(CodecError::CorruptBlock {
                detail: "wire offset overflow",
            });
        };
        if end > self.bytes.len() {
            return Err(CodecError::Truncated {
                expected: end as u64,
                actual: self.bytes.len() as u64,
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        self.ensure_remaining(len)?;
        let start = self.position();
        let end = start + len;
        assert!(
            end <= self.bytes.len(),
            "ensure_remaining keeps the cursor inside the buffer"
        );
        self.offset = end as u64;
        Ok(&self.bytes[start..end])
    }

    #[inline]
    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], CodecError> {
        let slice = self.read_bytes(N)?;
        let mut array = [0u8; N];
        array.copy_from_slice(slice);
        Ok(array)
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8, CodecError> {
        let [byte] = self.read_array::<1>()?;
        Ok(byte)
    }

    #[inline]
    pub(crate) fn read_u16_le(&mut self) -> Result<u16, CodecError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub(crate) fn read_u32_le(&mut self) -> Result<u32, CodecError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub(crate) fn read_u64_le(&mut self) -> Result<u64, CodecError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub(crate) fn read_u128_le(&mut self) -> Result<u128, CodecError> {
        Ok(u128::from_le_bytes(self.read_array::<16>()?))
    }

    /// Ensure all bytes in the input buffer have been consumed.
    #[inline]
    pub(crate) fn finish(self) -> Result<(), CodecError> {
        let remaining = self.remaining();
        if remaining != 0 {
            return Err(CodecError::TrailingBytes {
                remaining: remaining as u64,
            });
        }
        Ok(())
    }
}

// ================================================================================================
// 64-ELEMENT FOR MINI-BLOCK INTEGER WIRE PRIMITIVE (`PackedU32` / `PackedU16`)
// ================================================================================================
//
// Wire layout for `count` unsigned integers (`u32` or `u16`):
// - `count == 0`: 0 bytes.
// - `1 <= count <= 64`: 1 mini-block group directly on the wire.
// - `count > 64`: `payload_len: u32 LE`, followed by `ceil(count / 64)` consecutive groups
//   occupying exactly `payload_len` bytes. Because every group is at least 1 byte,
//   `payload_len >= ceil(count / 64)` guarantees `count <= 64 * payload_len` before allocation.
//
// Each group of `group_len` (`1..=64`) values:
// - `header: u8`: `(value_min_code << 6) | bit_width`, where:
//   - `bit_width = header & 0x3F`: bit width of `(value - min)` in `0..=32` (`0..=16` for `u16`).
//   - `value_min_code = header >> 6`: minimal LE byte width of `min`:
//     `0` -> `min == 0` (0B), `1` -> `u8` (`1..=255`), `2` -> `u16` (`256..=65535`),
//     `3` -> `u32` (`>= 65536`; invalid for `u16`).
// - `min`: `0`, `1`, `2`, or `4` bytes (LE).
// - `packed`: `ceil(group_len * bit_width / 8)` bytes, LSB-first bit-packed `(value - min)` deltas.
//
// Canonical invariants enforced on decode:
// 1. `min` uses the minimal `value_min_code`.
// 2. When `bit_width > 0`: at least one element has `delta == 0` (`min` is the true group minimum)
//    and `delta_max >= (1 << (bit_width - 1))` (`bit_width` is the exact minimal bit width).
// 3. Unused high bits in the final byte of `packed` (when `(group_len * bit_width) % 8 != 0`) are
//    `0`.
// 4. `min + delta_max` does not overflow `u32::MAX` (or `u16::MAX` for `u16`).

/// Canonical 2-bit base-width code for a group minimum `value_min`.
#[inline]
const fn value_min_code_of(value_min: u32) -> u8 {
    if value_min == 0 {
        0
    } else if value_min < 256 {
        1
    } else if value_min < 65_536 {
        2
    } else {
        3
    }
}

/// Byte length (`0`, `1`, `2`, or `4`) corresponding to `value_min_code` in `0..=3`.
#[inline]
const fn value_min_code_bytes(value_min_code: u8) -> usize {
    assert!(value_min_code <= 3, "value_min_code is a 2-bit field");
    match value_min_code {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        _ => panic!("value_min_code <= 3 is asserted above"),
    }
}

/// Minimal bit width (`0..=32`) able to represent `delta_max`.
#[inline]
const fn delta_bit_width(delta_max: u32) -> u32 {
    let bit_width = u32::BITS - delta_max.leading_zeros();
    assert!(bit_width <= u32::BITS, "a u32 delta needs at most 32 bits");
    if bit_width > 0 {
        assert!(
            delta_max >> (bit_width - 1) == 1,
            "bit_width is the minimal width: the top bit of delta_max is set"
        );
    }
    bit_width
}

/// Special `bit_width` tag (`63`, out of range of dense `0..=32`) indicating a Sparse FOR
/// mini-block.
const SPARSE_GROUP_BIT_WIDTH_TAG: u8 = 63;

/// Exact wire bytes of a single dense FOR mini-block group of `group_len` values that span
/// exactly `values` (the group's minimum and maximum).
#[inline]
#[must_use]
const fn packed_group_wire_len(group_len: usize, values: RangeInclusive<u32>) -> usize {
    assert!(group_len >= 1, "a packed group holds at least one value");
    assert!(
        group_len <= PACKED_GROUP_SIZE,
        "a packed group holds at most PACKED_GROUP_SIZE values"
    );
    let value_min = *values.start();
    let value_max = *values.end();
    assert!(value_min <= value_max, "the group range is non-empty");
    let bit_width = delta_bit_width(value_max - value_min) as usize;
    1 + value_min_code_bytes(value_min_code_of(value_min)) + (group_len * bit_width).div_ceil(8)
}

/// Exact payload bytes (after `header` + `value_min`) of a Sparse FOR group with `exception_count`
/// non-min elements packed at `bit_width` bits each (`k: u8`, `bit_width: u8`, `k` lane indices,
/// `ceil(k * bit_width / 8)` deltas).
#[inline]
#[must_use]
const fn sparse_group_payload_bytes(exception_count: usize, bit_width: usize) -> usize {
    2 + exception_count + (exception_count * bit_width).div_ceil(8)
}

/// Whether a group of `group_len` values with `exception_count` non-minimum values at `bit_width`
/// bits must use Sparse FOR: the writer chooses Sparse FOR exactly when this holds, and the reader
/// rejects a sparse group for which it does not.
#[inline]
const fn sparse_is_canonical(group_len: usize, exception_count: usize, bit_width: u32) -> bool {
    if bit_width == 0 {
        return false;
    }
    if exception_count == 0 {
        return false;
    }
    if exception_count >= group_len {
        return false;
    }
    let dense_payload = (group_len * bit_width as usize).div_ceil(8);
    sparse_group_payload_bytes(exception_count, bit_width as usize) < dense_payload
}

/// What sets one group's canonical wire size: its value range and how many of its values differ
/// from the minimum (the exceptions a Sparse FOR group stores).
#[derive(Clone, Copy, Debug)]
struct GroupStats {
    value_min: u32,
    value_max: u32,
    /// Values `!= value_min` (`0..=PACKED_GROUP_SIZE`).
    exception_count: u32,
}

impl GroupStats {
    /// Exact canonical wire bytes (dense OR sparse, whichever is strictly smaller) of a group of
    /// `group_len` values with these statistics.
    #[inline]
    #[must_use]
    const fn wire_len(self, group_len: usize) -> usize {
        let Self {
            value_min,
            value_max,
            exception_count,
        } = self;
        let exception_count = exception_count as usize;
        assert!(value_min <= value_max, "the group range is non-empty");
        assert!(
            exception_count <= group_len,
            "exceptions are a subset of the group's values"
        );
        if value_min == value_max {
            assert!(
                exception_count == 0,
                "a constant group has no non-minimum values"
            );
        }
        let bit_width = delta_bit_width(value_max - value_min);
        let base_bytes = 1 + value_min_code_bytes(value_min_code_of(value_min));
        if sparse_is_canonical(group_len, exception_count, bit_width) {
            return base_bytes + sparse_group_payload_bytes(exception_count, bit_width as usize);
        }
        base_bytes + (group_len * bit_width as usize).div_ceil(8)
    }
}

/// Largest wire size of one group of `group_len` values that all lie in `values`.
///
/// A group's local minimum `low` sets its base width (`0`, `1`, `2`, or `4` bytes) and its widest
/// delta (`value_max - low`). Within one base-width tier the smallest `low` has the widest delta,
/// so the worst case is at `value_min` or at a tier start (`1`, `256`, `65_536`) inside the range.
/// Sparse FOR is only chosen when strictly smaller than dense, so the dense size bounds both.
const fn packed_group_wire_bytes_bound(group_len: usize, values: RangeInclusive<u32>) -> usize {
    const TIER_STARTS: [u32; 3] = [1, 256, 65_536];
    let value_min = *values.start();
    let value_max = *values.end();
    let mut bound = packed_group_wire_len(group_len, value_min..=value_max);
    let mut index = 0;
    while index < TIER_STARTS.len() {
        let low = TIER_STARTS[index];
        if value_min < low && low <= value_max {
            let bytes = packed_group_wire_len(group_len, low..=value_max);
            if bytes > bound {
                bound = bytes;
            }
        }
        index += 1;
    }
    bound
}

/// Upper bound on the `PackedU32` wire bytes of any `count` values in `values`.
///
/// Tight: each 64-element group is charged the largest size a group in that range can take (see
/// [`packed_group_wire_bytes_bound`]). A group of two or more values holding that worst-case `low`
/// and `value_max` reaches it unless Sparse FOR is smaller.
#[inline]
#[must_use]
pub(crate) const fn estimate_packed_u32_range(count: usize, values: RangeInclusive<u32>) -> usize {
    if count == 0 {
        return 0;
    }
    if count <= PACKED_GROUP_SIZE {
        return packed_group_wire_bytes_bound(count, values);
    }
    let value_min = *values.start();
    let value_max = *values.end();
    let full_groups = count / PACKED_GROUP_SIZE;
    let remainder = count % PACKED_GROUP_SIZE;
    let mut total = PACKED_PAYLOAD_LEN_BYTES
        + full_groups * packed_group_wire_bytes_bound(PACKED_GROUP_SIZE, value_min..=value_max);
    if remainder > 0 {
        total += packed_group_wire_bytes_bound(remainder, value_min..=value_max);
    }
    total
}

/// Exact `PackedU32` wire byte count written by [`write_packed_u32_slice`] for `values`.
#[must_use]
pub(crate) fn packed_u32_slice_wire_len(values: &[u32]) -> usize {
    let mut sink = CountingSink::default();
    write_packed_u32_slice(values, &mut sink);
    u64_to_usize(sink.written_bytes())
}

/// Exact `PackedU32` wire byte count written by [`write_packed_u32_lens`] for `offsets`.
#[must_use]
pub(crate) fn packed_u32_lens_wire_len(offsets: &[u32]) -> usize {
    let mut sink = CountingSink::default();
    write_packed_u32_lens(offsets, &mut sink);
    u64_to_usize(sink.written_bytes())
}

/// Estimate full-block `PackedU32` wire bytes for `full_count` lengths extrapolated from a sample
/// prefix-sum `sample_offsets` array (exact when `sample_offsets.len() == full_count + 1`).
#[must_use]
pub(crate) fn estimate_packed_u32_lens_scaled(sample_offsets: &[u32], full_count: usize) -> usize {
    assert!(
        !sample_offsets.is_empty(),
        "a prefix-sum offsets array starts with offsets[0]"
    );
    let sample_count = sample_offsets.len() - 1;
    if full_count == 0 {
        return 0;
    }
    if sample_count == full_count {
        return packed_u32_lens_wire_len(sample_offsets);
    }
    if sample_count == 0 {
        return estimate_packed_u32_range(full_count, 0..=0);
    }
    let mut total_group_bytes = 0usize;
    let mut group_count = 0usize;
    let mut index = 0usize;
    while index < sample_count {
        let end = (index + PACKED_GROUP_SIZE).min(sample_count);
        let group_len = end - index;
        let first = sample_offsets[index + 1] - sample_offsets[index];
        let mut value_min = first;
        let mut value_max = first;
        for position in (index + 1)..end {
            let value = sample_offsets[position + 1] - sample_offsets[position];
            value_min = value_min.min(value);
            value_max = value_max.max(value);
        }
        let mut exception_count = 0usize;
        if value_min != value_max {
            for position in index..end {
                if sample_offsets[position + 1] - sample_offsets[position] != value_min {
                    exception_count += 1;
                }
            }
        }
        let target_len = if full_count > PACKED_GROUP_SIZE {
            PACKED_GROUP_SIZE
        } else {
            group_len
        };
        let projected_exception_count = if target_len == group_len {
            exception_count
        } else {
            (exception_count * target_len)
                .div_ceil(group_len)
                .min(target_len)
        };
        total_group_bytes += GroupStats {
            value_min,
            value_max,
            exception_count: narrow(projected_exception_count),
        }
        .wire_len(target_len);
        group_count += 1;
        index = end;
    }
    let full_group_average = (total_group_bytes as f64) / (group_count as f64);
    // One partial group is written in whole bytes, so its scaled size rounds up; many groups
    // average out, so their total rounds to nearest.
    if full_count <= PACKED_GROUP_SIZE {
        return f64_to_usize(
            ((full_group_average * (full_count as f64)) / (PACKED_GROUP_SIZE as f64)).ceil(),
        );
    }
    let full_groups = (full_count as f64) / (PACKED_GROUP_SIZE as f64);
    PACKED_PAYLOAD_LEN_BYTES + f64_to_usize((full_group_average * full_groups).round())
}

/// Estimate full-block `PackedU32` wire bytes for `full_count` values extrapolated from a sample
/// slice (exact when `sample_values.len() == full_count`).
#[must_use]
pub(crate) fn estimate_packed_u32_slice_scaled(sample_values: &[u32], full_count: usize) -> usize {
    let sample_count = sample_values.len();
    if full_count == 0 {
        return 0;
    }
    if sample_count == full_count {
        return packed_u32_slice_wire_len(sample_values);
    }
    if sample_count == 0 {
        return estimate_packed_u32_range(full_count, 0..=0);
    }
    let mut total_group_bytes = 0usize;
    let mut group_count = 0usize;
    for chunk in sample_values.chunks(PACKED_GROUP_SIZE) {
        let mut value_min = chunk[0];
        let mut value_max = chunk[0];
        for &value in &chunk[1..] {
            value_min = value_min.min(value);
            value_max = value_max.max(value);
        }
        let exception_count = if value_min == value_max {
            0
        } else {
            chunk.iter().filter(|&&value| value != value_min).count()
        };
        let target_len = if full_count > PACKED_GROUP_SIZE {
            PACKED_GROUP_SIZE
        } else {
            chunk.len()
        };
        let projected_exception_count = if target_len == chunk.len() {
            exception_count
        } else {
            (exception_count * target_len)
                .div_ceil(chunk.len())
                .min(target_len)
        };
        total_group_bytes += GroupStats {
            value_min,
            value_max,
            exception_count: narrow(projected_exception_count),
        }
        .wire_len(target_len);
        group_count += 1;
    }
    let full_group_average = (total_group_bytes as f64) / (group_count as f64);
    // One partial group is written in whole bytes, so its scaled size rounds up; many groups
    // average out, so their total rounds to nearest.
    if full_count <= PACKED_GROUP_SIZE {
        return f64_to_usize(
            ((full_group_average * (full_count as f64)) / (PACKED_GROUP_SIZE as f64)).ceil(),
        );
    }
    let full_groups = (full_count as f64) / (PACKED_GROUP_SIZE as f64);
    PACKED_PAYLOAD_LEN_BYTES + f64_to_usize((full_group_average * full_groups).round())
}

/// Bit-pack `deltas` (`0..=64` values, each fitting in `bit_width` bits) LSB-first into `out`.
fn write_packed_deltas(deltas: &[u32], bit_width: u8, out: &mut impl WireSink) {
    let count = deltas.len();
    match bit_width {
        0 => {}
        8 => {
            let mut buffer = [0u8; PACKED_GROUP_SIZE];
            for (target, &delta) in buffer[..count].iter_mut().zip(deltas.iter()) {
                *target = narrow(delta);
            }
            out.extend_bytes(&buffer[..count]);
        }
        16 => {
            let mut buffer = [0u8; PACKED_GROUP_SIZE * 2];
            for (index, &delta) in deltas.iter().enumerate() {
                let le = narrow::<u16, _>(delta).to_le_bytes();
                buffer[index * 2] = le[0];
                buffer[index * 2 + 1] = le[1];
            }
            out.extend_bytes(&buffer[..count * 2]);
        }
        32 => {
            let mut buffer = [0u8; PACKED_GROUP_SIZE * 4];
            for (index, &delta) in deltas.iter().enumerate() {
                buffer[index * 4..index * 4 + 4].copy_from_slice(&delta.to_le_bytes());
            }
            out.extend_bytes(&buffer[..count * 4]);
        }
        _ => {
            let bit_width_u32 = u32::from(bit_width);
            let mut bit_buffer = 0u64;
            let mut bits_in_buffer = 0u32;
            let mut buffer = [0u8; PACKED_GROUP_SIZE * 4];
            let mut out_len = 0usize;
            for &delta in deltas {
                bit_buffer |= u64::from(delta) << bits_in_buffer;
                bits_in_buffer += bit_width_u32;
                while bits_in_buffer >= 8 {
                    buffer[out_len] = (bit_buffer & 0xFF) as u8;
                    out_len += 1;
                    bit_buffer >>= 8;
                    bits_in_buffer -= 8;
                }
            }
            if bits_in_buffer > 0 {
                buffer[out_len] = (bit_buffer & 0xFF) as u8;
                out_len += 1;
            }
            assert_eq!(
                out_len,
                (count * usize::from(bit_width)).div_ceil(8),
                "the bit packer emits exactly ceil(count * bit_width / 8) bytes"
            );
            out.extend_bytes(&buffer[..out_len]);
        }
    }
}

/// Write a single canonical FOR mini-block group (`1 <= count <= 64`) from `values[..count]`,
/// automatically selecting Sparse FOR whenever it is strictly smaller than Dense FOR.
fn write_packed_group(values: &[u32], stats: GroupStats, out: &mut impl WireSink) {
    let count = values.len();
    assert!(count >= 1, "a packed group holds at least one value");
    assert!(
        count <= PACKED_GROUP_SIZE,
        "a packed group holds at most PACKED_GROUP_SIZE values"
    );
    let GroupStats {
        value_min,
        value_max,
        ..
    } = stats;
    let (actual_min, actual_max) = values
        .iter()
        .fold((u32::MAX, u32::MIN), |(low, high), &value| {
            (low.min(value), high.max(value))
        });
    assert_eq!(
        value_min, actual_min,
        "value_min is the group's true minimum"
    );
    assert_eq!(
        value_max, actual_max,
        "value_max is the group's true maximum"
    );
    let bit_width: u8 = narrow(delta_bit_width(value_max - value_min));
    assert!(bit_width <= 32, "a u32 delta needs at most 32 bits");
    let value_min_code = value_min_code_of(value_min);
    let start = out.written_bytes();

    let mut exception_indices = [0u8; PACKED_GROUP_SIZE];
    let mut exception_deltas = [0u32; PACKED_GROUP_SIZE];
    let mut exception_count = 0usize;
    if bit_width > 0 {
        for (lane, &value) in values.iter().enumerate() {
            if value != value_min {
                exception_indices[exception_count] = narrow(lane);
                exception_deltas[exception_count] = value - value_min;
                exception_count += 1;
            }
        }
    }
    let use_sparse = sparse_is_canonical(count, exception_count, u32::from(bit_width));

    let header = (value_min_code << 6)
        | if use_sparse {
            SPARSE_GROUP_BIT_WIDTH_TAG
        } else {
            bit_width
        };
    out.push_byte(header);
    match value_min_code {
        0 => {}
        1 => out.push_byte(narrow(value_min)),
        2 => out.write_u16_le(narrow(value_min)),
        _ => out.write_u32_le(value_min),
    }
    if use_sparse {
        out.push_byte(narrow(exception_count));
        out.push_byte(bit_width);
        out.extend_bytes(&exception_indices[..exception_count]);
        write_packed_deltas(&exception_deltas[..exception_count], bit_width, out);
    } else if bit_width > 0 {
        let mut dense_deltas = [0u32; PACKED_GROUP_SIZE];
        for (target, &value) in dense_deltas[..count].iter_mut().zip(values.iter()) {
            *target = value - value_min;
        }
        write_packed_deltas(&dense_deltas[..count], bit_width, out);
    } else {
        // `bit_width == 0`: every value equals `value_min`, so the header and base are the whole
        // group.
    }
    assert_eq!(
        out.written_bytes() - start,
        GroupStats {
            exception_count: narrow(exception_count),
            ..stats
        }
        .wire_len(count) as u64,
        "the written group matches the size the counting sink reports"
    );
}

/// Compute the [`GroupStats`] of a `u32` slice (`1..=64` elements).
#[inline]
fn u32_group_stats(chunk: &[u32]) -> GroupStats {
    let mut value_min = chunk[0];
    let mut value_max = chunk[0];
    for &value in &chunk[1..] {
        value_min = value_min.min(value);
        value_max = value_max.max(value);
    }
    let exception_count = if value_min == value_max {
        0
    } else {
        chunk.iter().filter(|&&value| value != value_min).count()
    };
    GroupStats {
        value_min,
        value_max,
        exception_count: narrow(exception_count),
    }
}

/// Compute the [`GroupStats`] of a `u16` slice (`1..=64` elements).
#[inline]
fn u16_group_stats(chunk: &[u16]) -> GroupStats {
    let mut value_min = chunk[0];
    let mut value_max = chunk[0];
    for &value in &chunk[1..] {
        value_min = value_min.min(value);
        value_max = value_max.max(value);
    }
    let exception_count = if value_min == value_max {
        0
    } else {
        chunk.iter().filter(|&&value| value != value_min).count()
    };
    GroupStats {
        value_min: u32::from(value_min),
        value_max: u32::from(value_max),
        exception_count: narrow(exception_count),
    }
}

/// Assert a multi-group packed array wrote its `payload_len` header plus exactly `payload_len`
/// group bytes: the write-side pair of the reader's `payload_len` check.
fn assert_packed_array_len(written: u64, payload_len: usize) {
    assert_eq!(
        written,
        (PACKED_PAYLOAD_LEN_BYTES + payload_len) as u64,
        "a packed array is its length header plus exactly payload_len group bytes"
    );
}

/// Write a slice of `u32` values using the canonical 64-element FOR mini-block format.
pub(crate) fn write_packed_u32_slice(values: &[u32], out: &mut impl WireSink) {
    let count = values.len();
    if count == 0 {
        return;
    }
    if count <= PACKED_GROUP_SIZE {
        let stats = u32_group_stats(values);
        if out.is_counting() {
            out.skip_bytes(stats.wire_len(count));
        } else {
            write_packed_group(values, stats, out);
        }
        return;
    }

    let mut payload_len = 0usize;
    for chunk in values.chunks(PACKED_GROUP_SIZE) {
        let stats = u32_group_stats(chunk);
        payload_len += stats.wire_len(chunk.len());
    }
    if out.is_counting() {
        out.skip_bytes(PACKED_PAYLOAD_LEN_BYTES + payload_len);
        return;
    }
    let start = out.written_bytes();
    out.write_u32_le(
        u32::try_from(payload_len).expect("block limits keep a packed array payload under 4 GiB"),
    );
    for chunk in values.chunks(PACKED_GROUP_SIZE) {
        let stats = u32_group_stats(chunk);
        write_packed_group(chunk, stats, out);
    }
    assert_packed_array_len(out.written_bytes() - start, payload_len);
}

/// Write a slice of `u16` values using the canonical 64-element FOR mini-block format.
pub(crate) fn write_packed_u16_slice(values: &[u16], out: &mut impl WireSink) {
    let count = values.len();
    if count == 0 {
        return;
    }
    if count <= PACKED_GROUP_SIZE {
        let stats = u16_group_stats(values);
        if out.is_counting() {
            out.skip_bytes(stats.wire_len(count));
        } else {
            let mut group = [0u32; PACKED_GROUP_SIZE];
            for (target, &raw) in group[..count].iter_mut().zip(values.iter()) {
                *target = u32::from(raw);
            }
            write_packed_group(&group[..count], stats, out);
        }
        return;
    }

    let mut payload_len = 0usize;
    for chunk in values.chunks(PACKED_GROUP_SIZE) {
        let stats = u16_group_stats(chunk);
        payload_len += stats.wire_len(chunk.len());
    }
    if out.is_counting() {
        out.skip_bytes(PACKED_PAYLOAD_LEN_BYTES + payload_len);
        return;
    }
    let start = out.written_bytes();
    out.write_u32_le(
        u32::try_from(payload_len).expect("block limits keep a packed array payload under 4 GiB"),
    );
    let mut group = [0u32; PACKED_GROUP_SIZE];
    for chunk in values.chunks(PACKED_GROUP_SIZE) {
        let stats = u16_group_stats(chunk);
        for (target, &raw) in group[..chunk.len()].iter_mut().zip(chunk.iter()) {
            *target = u32::from(raw);
        }
        write_packed_group(&group[..chunk.len()], stats, out);
    }
    assert_packed_array_len(out.written_bytes() - start, payload_len);
}

/// Write prefix-sum offsets as 64-element FOR mini-block element lengths (`offsets[i+1] - offsets[i]`).
pub(crate) fn write_packed_u32_lens(offsets: &[u32], out: &mut impl WireSink) {
    assert!(
        !offsets.is_empty(),
        "a prefix-sum offsets array starts with offsets[0]"
    );
    let count = offsets.len() - 1;
    if count == 0 {
        return;
    }
    let mut group = [0u32; PACKED_GROUP_SIZE];
    if count <= PACKED_GROUP_SIZE {
        for index in 0..count {
            group[index] = offsets[index + 1] - offsets[index];
        }
        let stats = u32_group_stats(&group[..count]);
        if out.is_counting() {
            out.skip_bytes(stats.wire_len(count));
        } else {
            write_packed_group(&group[..count], stats, out);
        }
        return;
    }

    let mut payload_len = 0usize;
    let mut index = 0usize;
    while index < count {
        let end = (index + PACKED_GROUP_SIZE).min(count);
        let group_len = end - index;
        for lane in 0..group_len {
            group[lane] = offsets[index + lane + 1] - offsets[index + lane];
        }
        let stats = u32_group_stats(&group[..group_len]);
        payload_len += stats.wire_len(group_len);
        index = end;
    }
    if out.is_counting() {
        out.skip_bytes(PACKED_PAYLOAD_LEN_BYTES + payload_len);
        return;
    }
    let start = out.written_bytes();
    out.write_u32_le(
        u32::try_from(payload_len).expect("block limits keep a packed array payload under 4 GiB"),
    );
    let mut index = 0usize;
    while index < count {
        let end = (index + PACKED_GROUP_SIZE).min(count);
        let group_len = end - index;
        for lane in 0..group_len {
            group[lane] = offsets[index + lane + 1] - offsets[index + lane];
        }
        let stats = u32_group_stats(&group[..group_len]);
        write_packed_group(&group[..group_len], stats, out);
        index = end;
    }
    assert_packed_array_len(out.written_bytes() - start, payload_len);
}

/// Parsed single FOR mini-block group header and borrowed delta slice.
struct ParsedGroup<'a> {
    value_min: u32,
    bit_width: u8,
    /// `None` for dense FOR (`packed` has `group_len` deltas); `Some(indices)` for sparse FOR
    /// (`indices.len() == k` strictly ascending lane indices, `packed` has `k` non-zero deltas).
    sparse_indices: Option<&'a [u8]>,
    packed: &'a [u8],
}

/// Element type of a packed integer array (`PackedU16` or `PackedU32`): bounds a group's delta
/// bit width and decoded values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedWidth {
    U16,
    U32,
}

impl PackedWidth {
    /// Widest dense delta bit width a group may declare.
    #[inline]
    const fn bit_width_max(self) -> u8 {
        match self {
            Self::U16 => 16,
            Self::U32 => 32,
        }
    }

    /// Largest value a group may decode to.
    #[inline]
    fn value_max(self) -> u32 {
        match self {
            Self::U16 => u32::from(u16::MAX),
            Self::U32 => u32::MAX,
        }
    }
}

/// Read canonical group minimum `value_min` for a 2-bit `value_min_code`.
#[inline]
fn read_canonical_value_min(
    reader: &mut WireReader<'_>,
    value_min_code: u8,
    width: PackedWidth,
) -> Result<u32, CodecError> {
    match value_min_code {
        0 => Ok(0u32),
        1 => {
            let value = u32::from(reader.read_u8()?);
            if value == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical packed integer base width",
                });
            }
            Ok(value)
        }
        2 => {
            let value = u32::from(reader.read_u16_le()?);
            if value < 256 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical packed integer base width",
                });
            }
            Ok(value)
        }
        _ => {
            if width == PackedWidth::U16 {
                return Err(CodecError::CorruptBlock {
                    detail: "packed u16 base width out of range",
                });
            }
            let value = reader.read_u32_le()?;
            if value < 65_536 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical packed integer base width",
                });
            }
            Ok(value)
        }
    }
}

/// Parse a single FOR mini-block group header (dense or sparse) from `reader` and validate
/// structural bounds, canonical `value_min_code`, `bit_width <= width.bit_width_max()`, and
/// canonical sparse-vs-dense choice.
#[inline]
fn parse_group<'a>(
    reader: &mut WireReader<'a>,
    group_len: usize,
    width: PackedWidth,
) -> Result<ParsedGroup<'a>, CodecError> {
    let bit_width_max = width.bit_width_max();
    let header = reader.read_u8()?;
    let bit_width_field = header & 0x3F;
    let value_min_code = header >> 6;
    if bit_width_field == SPARSE_GROUP_BIT_WIDTH_TAG {
        let value_min = read_canonical_value_min(reader, value_min_code, width)?;
        let exception_count = usize::from(reader.read_u8()?);
        let bit_width = reader.read_u8()?;
        if bit_width > bit_width_max {
            return Err(CodecError::CorruptBlock {
                detail: "invalid sparse packed integer group header",
            });
        }
        if !sparse_is_canonical(group_len, exception_count, u32::from(bit_width)) {
            return Err(CodecError::CorruptBlock {
                detail: "non-canonical sparse packed integer group",
            });
        }
        let sparse_indices = reader.read_bytes(exception_count)?;
        let packed_bytes = (exception_count * usize::from(bit_width)).div_ceil(8);
        let packed = reader.read_bytes(packed_bytes)?;
        return Ok(ParsedGroup {
            value_min,
            bit_width,
            sparse_indices: Some(sparse_indices),
            packed,
        });
    }
    if bit_width_field > bit_width_max {
        return Err(CodecError::CorruptBlock {
            detail: "packed integer bit_width out of range",
        });
    }
    let value_min = read_canonical_value_min(reader, value_min_code, width)?;
    let packed_bytes = (group_len * usize::from(bit_width_field)).div_ceil(8);
    let packed = reader.read_bytes(packed_bytes)?;
    Ok(ParsedGroup {
        value_min,
        bit_width: bit_width_field,
        sparse_indices: None,
        packed,
    })
}

/// Unpack `count` (`1..=64`) LSB-first `bit_width`-bit deltas (`bit_width > 0`) into
/// `deltas[..count]`, checking zero trailing padding bits and returning `(has_zero, delta_max)`.
fn unpack_deltas_checked(
    packed: &[u8],
    count: usize,
    bit_width: u8,
    deltas: &mut [u32],
) -> Result<(bool, u32), CodecError> {
    let total_bits = count * usize::from(bit_width);
    assert_eq!(
        packed.len(),
        total_bits.div_ceil(8),
        "parse_group borrows exactly ceil(count * bit_width / 8) packed bytes"
    );
    let tail_bits: u32 = narrow(total_bits & BYTE_BIT_MASK);
    if tail_bits != 0 && packed[packed.len() - 1] >> tail_bits != 0 {
        return Err(CodecError::CorruptBlock {
            detail: "packed integer group has non-zero padding bits",
        });
    }
    let mut has_zero = false;
    let mut delta_max = 0u32;
    match bit_width {
        8 => {
            for (target, &byte) in deltas[..count].iter_mut().zip(packed.iter()) {
                let delta = u32::from(byte);
                has_zero |= delta == 0;
                delta_max = delta_max.max(delta);
                *target = delta;
            }
        }
        16 => {
            for (target, chunk) in deltas[..count]
                .iter_mut()
                .zip(packed.as_chunks::<2>().0.iter())
            {
                let delta = u32::from(u16::from_le_bytes(*chunk));
                has_zero |= delta == 0;
                delta_max = delta_max.max(delta);
                *target = delta;
            }
        }
        32 => {
            for (target, chunk) in deltas[..count]
                .iter_mut()
                .zip(packed.as_chunks::<4>().0.iter())
            {
                let delta = u32::from_le_bytes(*chunk);
                has_zero |= delta == 0;
                delta_max = delta_max.max(delta);
                *target = delta;
            }
        }
        _ => {
            let bit_width_u32 = u32::from(bit_width);
            let mask = (1u64 << bit_width_u32) - 1;
            let mut bit_buffer = 0u64;
            let mut bits_in_buffer = 0u32;
            let mut byte_index = 0usize;
            for target in &mut deltas[..count] {
                while bits_in_buffer < bit_width_u32 {
                    bit_buffer |= u64::from(packed[byte_index]) << bits_in_buffer;
                    byte_index += 1;
                    bits_in_buffer += 8;
                }
                let delta: u32 = narrow(bit_buffer & mask);
                bit_buffer >>= bit_width_u32;
                bits_in_buffer -= bit_width_u32;
                has_zero |= delta == 0;
                delta_max = delta_max.max(delta);
                *target = delta;
            }
        }
    }
    Ok((has_zero, delta_max))
}

/// Unpack and canonically validate one FOR mini-block group (`1 <= group_len <= 64`) into
/// `out[..group_len]`.
fn unpack_group_checked(
    group: ParsedGroup<'_>,
    group_len: usize,
    width: PackedWidth,
    out: &mut [u32; PACKED_GROUP_SIZE],
) -> Result<(), CodecError> {
    let value_max_limit = width.value_max();
    let ParsedGroup {
        value_min,
        bit_width,
        sparse_indices,
        packed,
    } = group;
    if bit_width == 0 {
        out[..group_len].fill(value_min);
        return Ok(());
    }
    if let Some(indices) = sparse_indices {
        let exception_count = indices.len();
        let mut exception_deltas = [0u32; PACKED_GROUP_SIZE];
        let (has_zero, delta_max) =
            unpack_deltas_checked(packed, exception_count, bit_width, &mut exception_deltas)?;
        if has_zero || (delta_max >> (u32::from(bit_width) - 1)) == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "non-canonical sparse packed integer group delta or width",
            });
        }
        let Some(group_max) = value_min.checked_add(delta_max) else {
            return Err(CodecError::CorruptBlock {
                detail: "packed integer value overflow",
            });
        };
        if group_max > value_max_limit {
            return Err(CodecError::CorruptBlock {
                detail: "packed integer value exceeds type range",
            });
        }
        out[..group_len].fill(value_min);
        let mut previous_index: Option<usize> = None;
        for (position, &raw_index) in indices.iter().enumerate() {
            let lane = usize::from(raw_index);
            if lane >= group_len || previous_index.is_some_and(|previous| lane <= previous) {
                return Err(CodecError::CorruptBlock {
                    detail: "sparse packed integer indices not strictly ascending in bounds",
                });
            }
            previous_index = Some(lane);
            out[lane] = value_min + exception_deltas[position];
        }
        return Ok(());
    }

    let (has_zero, delta_max) = unpack_deltas_checked(packed, group_len, bit_width, out)?;
    if !has_zero || (delta_max >> (u32::from(bit_width) - 1)) == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "non-canonical packed integer group width or base",
        });
    }
    let Some(group_max) = value_min.checked_add(delta_max) else {
        return Err(CodecError::CorruptBlock {
            detail: "packed integer value overflow",
        });
    };
    if group_max > value_max_limit {
        return Err(CodecError::CorruptBlock {
            detail: "packed integer value exceeds type range",
        });
    }
    if value_min != 0 {
        for slot in &mut out[..group_len] {
            *slot += value_min;
        }
    }
    Ok(())
}

/// Read the raw payload slice covering all groups of a `PackedU32`/`PackedU16` array in `O(1)`,
/// validating `payload_len >= ceil(count / 64)` and buffer bounds **before** any allocation.
fn borrow_packed_groups_raw<'a>(
    reader: &mut WireReader<'a>,
    count: usize,
    width: PackedWidth,
) -> Result<&'a [u8], CodecError> {
    if count == 0 {
        return Ok(&[]);
    }
    if count <= PACKED_GROUP_SIZE {
        let start = reader.position();
        // Validate and skip the group (`?` propagates bad input); the caller borrows its bytes.
        let _ = parse_group(reader, count, width)?;
        return Ok(reader.slice_from(start));
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    let payload_len = reader.read_u32_le()? as usize;
    if payload_len < group_count {
        return Err(CodecError::CorruptBlock {
            detail: "packed integer payload too short for group count",
        });
    }
    reader.read_bytes(payload_len)
}

/// Zero-copy borrowed view over a serialized `PackedU32` wire array (`O(1)` open, zero allocation
/// for `sum()` and for `count <= 64` `get()`, and lazy `O(G)` group-offset indexing for `O(1)`
/// random access when `count > 64`).
#[derive(Debug, Clone)]
pub(crate) struct BorrowedPackedU32<'a> {
    count: u32,
    raw: &'a [u8],
    group_offsets: OnceLock<Result<Vec<u32>, CodecError>>,
}

impl<'a> BorrowedPackedU32<'a> {
    /// Borrow a `PackedU32` array of `count` elements from `reader` in strict `O(1)` time.
    pub(crate) fn borrow(reader: &mut WireReader<'a>, count: u32) -> Result<Self, CodecError> {
        let raw = borrow_packed_groups_raw(reader, count as usize, PackedWidth::U32)?;
        Ok(Self {
            count,
            raw,
            group_offsets: OnceLock::new(),
        })
    }

    /// Number of elements, widened once for indexing.
    #[inline(always)]
    const fn len(&self) -> usize {
        self.count as usize
    }

    /// Compute the exact `u32` sum of all elements with **zero heap allocation**, checking for
    /// truncation, structural corruption, and 32-bit overflow.
    pub(crate) fn sum(&self) -> Result<u32, CodecError> {
        if self.count == 0 {
            return Ok(0);
        }
        let mut reader = WireReader::new(self.raw);
        let mut total = 0u32;
        let mut remaining = self.len();
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
        while remaining > 0 {
            let group_len = remaining.min(PACKED_GROUP_SIZE);
            let group = parse_group(&mut reader, group_len, PackedWidth::U32)?;
            if group.bit_width == 0 {
                let group_sum = group.value_min.checked_mul(narrow(group_len)).ok_or(
                    CodecError::CorruptBlock {
                        detail: "compact length prefix-sum overflow",
                    },
                )?;
                total = total
                    .checked_add(group_sum)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "compact length prefix-sum overflow",
                    })?;
            } else {
                unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
                for &value in &group_buffer[..group_len] {
                    total = total.checked_add(value).ok_or(CodecError::CorruptBlock {
                        detail: "compact length prefix-sum overflow",
                    })?;
                }
            }
            remaining -= group_len;
        }
        reader.finish()?;
        Ok(total)
    }

    /// Stream every group's unpacked values into `visit` with **zero heap allocation**.
    pub(crate) fn for_each_group(&self, mut visit: impl FnMut(&[u32])) -> Result<(), CodecError> {
        if self.count == 0 {
            return Ok(());
        }
        let mut reader = WireReader::new(self.raw);
        let mut remaining = self.len();
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
        while remaining > 0 {
            let group_len = remaining.min(PACKED_GROUP_SIZE);
            let group = parse_group(&mut reader, group_len, PackedWidth::U32)?;
            unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
            visit(&group_buffer[..group_len]);
            remaining -= group_len;
        }
        reader.finish()
    }

    /// Lazily build the `ceil(count / 64)` group byte-offset index for `O(1)` random access when
    /// `count > 64`.
    fn group_offsets(&self) -> Result<&[u32], CodecError> {
        let cached = self.group_offsets.get_or_init(|| {
            let group_count = self.len().div_ceil(PACKED_GROUP_SIZE);
            let mut offsets = Vec::with_capacity(group_count);
            let mut reader = WireReader::new(self.raw);
            let mut remaining = self.len();
            while remaining > 0 {
                let offset =
                    u32::try_from(reader.position()).map_err(|_| CodecError::CorruptBlock {
                        detail: "packed integer group offset overflow",
                    })?;
                offsets.push(offset);
                let group_len = remaining.min(PACKED_GROUP_SIZE);
                // Validate and skip the group; only its start offset is recorded.
                let _ = parse_group(&mut reader, group_len, PackedWidth::U32)?;
                remaining -= group_len;
            }
            reader.finish()?;
            Ok(offsets)
        });
        match cached {
            Ok(offsets) => Ok(offsets.as_slice()),
            Err(err) => Err(err.clone()),
        }
    }

    /// Read the `index`-th element (`index < self.count`) in `O(1)` time without materializing the
    /// full array.
    #[inline]
    pub(crate) fn get(&self, index: usize) -> Result<u32, CodecError> {
        assert!(
            index < self.len(),
            "callers bounds-check index against the array count before get"
        );
        let (group_start, group_len, lane) = if self.len() <= PACKED_GROUP_SIZE {
            (0usize, self.len(), index)
        } else {
            let offsets = self.group_offsets()?;
            let group_index = index / PACKED_GROUP_SIZE;
            let lane = index % PACKED_GROUP_SIZE;
            let group_len = (self.len() - group_index * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
            (offsets[group_index] as usize, group_len, lane)
        };
        let mut reader = WireReader::new(&self.raw[group_start..]);
        let group = parse_group(&mut reader, group_len, PackedWidth::U32)?;
        let delta = match group.sparse_indices {
            None => read_packed_lane(group.bit_width, group.packed, lane),
            Some(indices) => match indices.binary_search(&narrow(lane)) {
                Ok(exception_offset) => {
                    read_packed_lane(group.bit_width, group.packed, exception_offset)
                }
                Err(_) => 0,
            },
        };
        group
            .value_min
            .checked_add(delta)
            .ok_or(CodecError::CorruptBlock {
                detail: "packed integer value overflow",
            })
    }
}

/// Extract the `lane`-th `bit_width`-bit unsigned integer (LSB-first) from `packed` in `O(1)`.
#[inline(always)]
fn read_packed_lane(bit_width: u8, packed: &[u8], lane: usize) -> u32 {
    match bit_width {
        0 => 0,
        8 => u32::from(packed[lane]),
        16 => {
            let position = lane * 2;
            u32::from(u16::from_le_bytes([packed[position], packed[position + 1]]))
        }
        32 => {
            let position = lane * 4;
            u32::from_le_bytes([
                packed[position],
                packed[position + 1],
                packed[position + 2],
                packed[position + 3],
            ])
        }
        _ => {
            assert!(
                bit_width < 32,
                "dense widths are 0..=32 and 0, 8, 16, 32 are matched above"
            );
            let bit_width_usize = usize::from(bit_width);
            let bit_offset = lane * bit_width_usize;
            assert!(
                bit_offset + bit_width_usize <= packed.len() * 8,
                "callers check lane < group_len, so the lane's bits lie inside packed"
            );
            let byte_offset = bit_offset >> BYTE_SHIFT;
            let bit_shift: u32 = narrow(bit_offset & BYTE_BIT_MASK);
            let mask = (1u64 << u32::from(bit_width)) - 1;
            let avail = (packed.len() - byte_offset).min(5);
            let mut word = 0u64;
            for offset in 0..avail {
                word |= u64::from(packed[byte_offset + offset]) << (offset * 8);
            }
            narrow((word >> bit_shift) & mask)
        }
    }
}

/// Read `count` `PackedU16` values, validating bounds, canonical group encoding, and `u16` range
/// before/during decoding.
pub(crate) fn read_packed_u16_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u16>, CodecError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U16)?;
    let mut values = Vec::with_capacity(count);
    let mut inner = WireReader::new(raw);
    let mut remaining = count;
    let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
    while remaining > 0 {
        let group_len = remaining.min(PACKED_GROUP_SIZE);
        let group = parse_group(&mut inner, group_len, PackedWidth::U16)?;
        unpack_group_checked(group, group_len, PackedWidth::U16, &mut group_buffer)?;
        for &value in &group_buffer[..group_len] {
            values.push(narrow(value));
        }
        remaining -= group_len;
    }
    inner.finish()?;
    Ok(values)
}

/// Read `count` `PackedU32` values, validating bounds and canonical group encoding.
pub(crate) fn read_packed_u32_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U32)?;
    let mut values = Vec::with_capacity(count);
    let mut inner = WireReader::new(raw);
    let mut remaining = count;
    let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
    while remaining > 0 {
        let group_len = remaining.min(PACKED_GROUP_SIZE);
        let group = parse_group(&mut inner, group_len, PackedWidth::U32)?;
        unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
        values.extend_from_slice(&group_buffer[..group_len]);
        remaining -= group_len;
    }
    inner.finish()?;
    Ok(values)
}

/// Read `count` `PackedU32` values and also return the exact raw wire bytes consumed from `reader`.
pub(crate) fn read_packed_u32_slice_with_raw<'a>(
    reader: &mut WireReader<'a>,
    count: usize,
) -> Result<(Vec<u32>, &'a [u8]), CodecError> {
    let wire_start = reader.position();
    let values = read_packed_u32_slice(reader, count)?;
    let raw_wire = reader.slice_from(wire_start);
    Ok((values, raw_wire))
}

/// Read `count` `PackedU32` element lengths and accumulate them directly into `count + 1`
/// prefix-sum offsets, enforcing canonical encoding and `u32` overflow bounds in one pass.
pub(crate) fn read_packed_u32_lens(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U32)?;
    let offset_count = count.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "prefix-sum offset count overflow",
    })?;
    let mut offsets = Vec::with_capacity(offset_count);
    offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut inner = WireReader::new(raw);
    let mut remaining = count;
    let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
    while remaining > 0 {
        let group_len = remaining.min(PACKED_GROUP_SIZE);
        let group = parse_group(&mut inner, group_len, PackedWidth::U32)?;
        if group.bit_width == 0 {
            let step = group.value_min;
            for _ in 0..group_len {
                running_offset =
                    running_offset
                        .checked_add(step)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "prefix-sum offset overflow",
                        })?;
                offsets.push(running_offset);
            }
        } else {
            unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
            for &element_len in &group_buffer[..group_len] {
                running_offset =
                    running_offset
                        .checked_add(element_len)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "prefix-sum offset overflow",
                        })?;
                offsets.push(running_offset);
            }
        }
        remaining -= group_len;
    }
    inner.finish()?;
    Ok(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "skip_bytes is only valid on a counting sink")]
    fn skip_bytes_on_materializing_sink_panics_instead_of_dropping_bytes() {
        let mut out = Vec::new();
        out.skip_bytes(4);
    }

    #[test]
    #[should_panic(expected = "callers bounds-check index")]
    fn borrowed_packed_get_past_count_panics_instead_of_returning_wrong_value() {
        let values = [3u32, 9, 3, 3, 3, 3, 3, 3];
        let mut buffer = Vec::new();
        write_packed_u32_slice(&values, &mut buffer);
        let mut reader = WireReader::new(&buffer);
        let borrowed = BorrowedPackedU32::borrow(
            &mut reader,
            u32::try_from(values.len()).expect("test sizes fit u32"),
        )
        .expect("valid array");
        let _ = borrowed.get(values.len());
    }

    #[test]
    #[should_panic(expected = "parse_group borrows exactly")]
    fn unpack_deltas_with_short_payload_panics_instead_of_keeping_stale_values() {
        let mut deltas = [7u32; PACKED_GROUP_SIZE];
        let _ = unpack_deltas_checked(&[1, 2], 4, 8, &mut deltas);
    }

    #[test]
    fn packed_u32_roundtrip_all_bit_widths_and_group_counts() {
        let cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![0],
            vec![42],
            vec![4096],
            vec![100_000],
            vec![0, 1, 255],
            vec![36; 10],
            vec![36; 64],
            vec![36; 65],
            vec![36; 200],
            vec![0, 256, 65_535],
            vec![0, 65_536, 1_000_000],
            vec![u32::MAX - 5, u32::MAX - 1, u32::MAX],
            (0u32..300)
                .map(|index| {
                    if index < 64 {
                        50
                    } else if index < 128 {
                        1000 + (index % 7)
                    } else if index < 192 {
                        70_000 + (index % 256)
                    } else {
                        (index * 997) % 100_000
                    }
                })
                .collect(),
        ];

        for values in cases {
            let mut buffer = Vec::new();
            write_packed_u32_slice(&values, &mut buffer);
            let mut counter = CountingSink::default();
            write_packed_u32_slice(&values, &mut counter);
            assert_eq!(buffer.len() as u64, counter.written_bytes());
            assert_eq!(buffer.len(), packed_u32_slice_wire_len(&values));

            let mut reader = WireReader::new(&buffer);
            let Ok(decoded) = read_packed_u32_slice(&mut reader, values.len()) else {
                panic!(
                    "read_packed_u32_slice should succeed for len={}",
                    values.len()
                );
            };
            assert_eq!(decoded, values);
            assert!(reader.finish().is_ok());

            // Verify BorrowedPackedU32 sum() and O(1) get() match every element.
            let mut b_reader = WireReader::new(&buffer);
            let Ok(borrowed) = BorrowedPackedU32::borrow(
                &mut b_reader,
                u32::try_from(values.len()).expect("test sizes fit u32"),
            ) else {
                panic!("BorrowedPackedU32::borrow should succeed");
            };
            assert!(b_reader.finish().is_ok());
            if let Some(expected_sum) = values.iter().try_fold(0u32, |acc, &v| acc.checked_add(v)) {
                assert_eq!(borrowed.sum().ok(), Some(expected_sum));
            }
            for (index, &want) in values.iter().enumerate() {
                assert_eq!(borrowed.get(index).ok(), Some(want));
            }
        }
    }

    #[test]
    fn packed_u32_every_bit_width_0_to_32() {
        for bit_width in 0u32..=32 {
            let delta_max = if bit_width == 0 {
                0
            } else if bit_width == 32 {
                u32::MAX
            } else {
                (1u32 << bit_width) - 1
            };
            let value_min = if bit_width == 32 { 0 } else { 17 };
            let values: Vec<u32> = (0..130)
                .map(|i| match i % 4 {
                    0 => value_min,
                    1 => value_min + delta_max,
                    2 => value_min + (delta_max / 2),
                    _ => value_min + (delta_max >> 1),
                })
                .collect();
            let mut buffer = Vec::new();
            write_packed_u32_slice(&values, &mut buffer);
            assert_eq!(buffer.len(), packed_u32_slice_wire_len(&values));
            let mut reader = WireReader::new(&buffer);
            let decoded = read_packed_u32_slice(&mut reader, values.len()).expect("roundtrip");
            assert_eq!(decoded, values, "failed at bit_width={bit_width}");
            assert!(reader.finish().is_ok());

            let mut b_reader = WireReader::new(&buffer);
            let borrowed = BorrowedPackedU32::borrow(
                &mut b_reader,
                u32::try_from(values.len()).expect("test sizes fit u32"),
            )
            .expect("borrow");
            for index in [0, 1, 2, 3, 63, 64, 65, 128, 129] {
                assert_eq!(
                    borrowed.get(index).expect("get"),
                    values[index],
                    "get bit_width={bit_width} index={index}"
                );
            }
        }
    }

    #[test]
    fn packed_u32_range_estimate_is_an_upper_bound_on_written_bytes() {
        // Values where a group's base width (0/1/2/4 bytes) or delta bit width changes.
        const EDGES: [u32; 15] = [
            0,
            1,
            2,
            127,
            128,
            255,
            256,
            257,
            65_535,
            65_536,
            65_537,
            1 << 24,
            1 << 31,
            u32::MAX - 1,
            u32::MAX,
        ];
        for &value_min in &EDGES {
            for &value_max in EDGES.iter().filter(|&&value| value >= value_min) {
                // Every group alternates `low` and `high`, so its local range is `[low, high]`.
                for &low in EDGES
                    .iter()
                    .filter(|&&value| (value_min..=value_max).contains(&value))
                {
                    for &high in EDGES
                        .iter()
                        .filter(|&&value| (low..=value_max).contains(&value))
                    {
                        for count in [1usize, 2, 63, 64, 65, 130] {
                            let values: Vec<u32> = (0..count)
                                .map(|index| if index % 2 == 0 { low } else { high })
                                .collect();
                            let estimate = estimate_packed_u32_range(count, value_min..=value_max);
                            let written = packed_u32_slice_wire_len(&values);
                            assert!(
                                estimate >= written,
                                "range [{value_min}, {value_max}] count={count} group [{low}, {high}]: \
                                 estimate {estimate} < written {written}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_u16_roundtrip_and_limits() {
        let values: Vec<u16> = (0u16..150).map(|i| (i * 400) % 65_000).collect();
        let mut buffer = Vec::new();
        write_packed_u16_slice(&values, &mut buffer);
        let mut counter = CountingSink::default();
        write_packed_u16_slice(&values, &mut counter);
        assert_eq!(buffer.len() as u64, counter.written_bytes());
        let mut reader = WireReader::new(&buffer);
        let decoded = read_packed_u16_slice(&mut reader, values.len()).expect("u16 roundtrip");
        assert_eq!(decoded, values);
        assert!(reader.finish().is_ok());
    }

    #[test]
    fn packed_u32_rejects_bad_bit_width_non_canonical_padding_and_overflow() {
        // 1. bit_width = 33 (> 32) rejected.
        let mut reader = WireReader::new(&[33]);
        assert!(matches!(
            read_packed_u32_slice(&mut reader, 1),
            Err(CodecError::CorruptBlock {
                detail: "packed integer bit_width out of range"
            })
        ));

        // 2. Non-canonical value_min_code = 1 with min = 0.
        let mut reader = WireReader::new(&[0x40, 0]);
        assert!(matches!(
            read_packed_u32_slice(&mut reader, 1),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical packed integer base width"
            })
        ));

        // 3. Non-canonical value_min_code = 2 with min = 5 (< 256).
        let mut reader = WireReader::new(&[0x80, 5, 0]);
        assert!(matches!(
            read_packed_u32_slice(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical packed integer base width"
            })
        ));

        // 4. Non-canonical bit_width = 2 when delta_max = 1 (needs bit_width = 1).
        let mut reader = WireReader::new(&[0x02, 0b0000_0100]);
        assert!(matches!(
            read_packed_u32_slice(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical packed integer group width or base"
            })
        ));

        // 5. Non-canonical base: min = 0, deltas = [1, 2] (no delta == 0!).
        let mut reader = WireReader::new(&[0x02, 0b0000_1001]);
        assert!(matches!(
            read_packed_u32_slice(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical packed integer group width or base"
            })
        ));

        // 6. Non-zero trailing padding bits for count = 2, bit_width = 1 (2 bits used, bit 2 set!).
        let mut reader = WireReader::new(&[0x01, 0b0000_0110]);
        assert!(matches!(
            read_packed_u32_slice(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "packed integer group has non-zero padding bits"
            })
        ));
    }

    #[test]
    fn packed_u32_rejects_overflow_oom_bombs_and_u16_range() {
        // 1. Prefix-sum u32 overflow rejected.
        let mut buffer = Vec::new();
        write_packed_u32_slice(&[u32::MAX, 1], &mut buffer);
        let mut reader = WireReader::new(&buffer);
        assert!(matches!(
            read_packed_u32_lens(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "prefix-sum offset overflow"
            })
        ));

        // 8. OOM bomb: count = 2_000_000_000 with payload_len = 0 rejected before allocation.
        let mut reader = WireReader::new(&[0, 0, 0, 0]);
        assert!(matches!(
            read_packed_u32_lens(&mut reader, 2_000_000_000),
            Err(CodecError::CorruptBlock {
                detail: "packed integer payload too short for group count"
            })
        ));

        // 9. OOM bomb: count = 2_000_000_000 with payload_len = 31_250_000 in 4B buffer -> Truncated.
        let big_len = 31_250_000u32.to_le_bytes();
        let mut reader = WireReader::new(&big_len);
        assert!(matches!(
            read_packed_u32_lens(&mut reader, 2_000_000_000),
            Err(CodecError::Truncated { .. })
        ));

        // 10. PackedU16 rejects value_min_code = 3 (u32 base) and min + delta > u16::MAX.
        let mut reader = WireReader::new(&[0xC0, 0, 0, 1, 0]);
        assert!(matches!(
            read_packed_u16_slice(&mut reader, 1),
            Err(CodecError::CorruptBlock {
                detail: "packed u16 base width out of range"
            })
        ));
        // min = 65535 (value_min_code=2), bit_width = 1, deltas = [0, 1] -> 65536 > u16::MAX.
        let mut reader = WireReader::new(&[0x81, 0xFF, 0xFF, 0b10]);
        assert!(matches!(
            read_packed_u16_slice(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "packed integer value exceeds type range"
            })
        ));
    }

    #[test]
    fn packed_u32_sparse_roundtrip_and_borrow() {
        // Build multi-group array mixing sparse min==0, sparse min>0, dense, and constant groups.
        let mut values = vec![0u32; 200];
        // Group 0 (0..64): min=0, 3 large non-zero deltas -> sparse wins over 64 * 12b = 96B.
        values[3] = 3000;
        values[27] = 1500;
        values[63] = 4095;
        // Group 1 (64..128): min=500, 2 non-zero deltas -> sparse with value_min_code=2.
        for v in &mut values[64..128] {
            *v = 500;
        }
        values[64 + 10] = 500 + 70_000;
        values[64 + 50] = 500 + 1024;
        // Group 2 (128..192): constant group.
        for v in &mut values[128..192] {
            *v = 42;
        }
        // Group 3 (192..200): partial tail (8 elements), min=0, 1 big delta -> 2+1+4=7 < 8*25b/8=25.
        values[195] = 1 << 24;

        let mut buffer = Vec::new();
        write_packed_u32_slice(&values, &mut buffer);
        let mut counter = CountingSink::default();
        write_packed_u32_slice(&values, &mut counter);
        assert_eq!(buffer.len() as u64, counter.written_bytes());
        // Group 0 header (after 4B payload_len) must carry SPARSE_GROUP_BIT_WIDTH_TAG (63).
        assert_eq!(buffer[4] & 0x3F, SPARSE_GROUP_BIT_WIDTH_TAG);

        // Slice roundtrip.
        let mut reader = WireReader::new(&buffer);
        let decoded = read_packed_u32_slice(&mut reader, values.len()).expect("sparse roundtrip");
        assert_eq!(decoded, values);
        assert!(reader.finish().is_ok());

        // Zero-copy BorrowedPackedU32::get() parity across every index.
        let mut borrow_reader = WireReader::new(&buffer);
        let borrowed = BorrowedPackedU32::borrow(
            &mut borrow_reader,
            u32::try_from(values.len()).expect("test sizes fit u32"),
        )
        .expect("sparse borrow");
        assert!(borrow_reader.finish().is_ok());
        for (index, &expected) in values.iter().enumerate() {
            assert_eq!(
                borrowed.get(index),
                Ok(expected),
                "borrowed mismatch at {index}"
            );
        }

        // Prefix-sum `read_packed_u32_lens` roundtrip.
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(0u32);
        for &v in &values {
            offsets.push(offsets.last().unwrap() + v);
        }
        let mut lens_wire = Vec::new();
        write_packed_u32_lens(&offsets, &mut lens_wire);
        let mut lens_reader = WireReader::new(&lens_wire);
        let decoded_offsets =
            read_packed_u32_lens(&mut lens_reader, values.len()).expect("sparse lens roundtrip");
        assert_eq!(decoded_offsets, offsets);
        assert!(lens_reader.finish().is_ok());
    }

    #[test]
    fn packed_u32_sparse_rejects_non_canonical_encodings() {
        // Non-canonical sparse wire rejection cases (single 64-element group).
        // 1. k == 0 rejected.
        let mut r = WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 0, 8]);
        assert!(matches!(
            read_packed_u32_slice(&mut r, 64),
            Err(CodecError::CorruptBlock { .. })
        ));
        // 2. Non-ascending lane indices ([5, 5]) rejected.
        let mut r = WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 2, 8, 5, 5, 200, 100]);
        assert!(matches!(
            read_packed_u32_slice(&mut r, 64),
            Err(CodecError::CorruptBlock { .. })
        ));
        // 3. Out-of-bounds lane index (64 >= 64) rejected.
        let mut r = WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 1, 8, 64, 200]);
        assert!(matches!(
            read_packed_u32_slice(&mut r, 64),
            Err(CodecError::CorruptBlock { .. })
        ));
        // 4. Zero delta inside sparse payload rejected.
        let mut r = WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 2, 8, 1, 2, 0, 200]);
        assert!(matches!(
            read_packed_u32_slice(&mut r, 64),
            Err(CodecError::CorruptBlock { .. })
        ));
        // 5. Sparse payload not strictly smaller than dense (bit_width=1, k=8: 2+8+1=11 >= 8)
        //    rejected.
        let mut r = WireReader::new(&[
            SPARSE_GROUP_BIT_WIDTH_TAG,
            8,
            1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            0xFF,
        ]);
        assert!(matches!(
            read_packed_u32_slice(&mut r, 64),
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
