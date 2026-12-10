//! Checked wire-format reader, single-source-of-truth writer sink, and 64-element FOR mini-block
//! packed integer primitive (`PackedU32` / `PackedU16`).
//!
//! All untrusted deserialization flows through [`WireReader`], which uses checked arithmetic
//! and validates slice bounds *before* allocating memory so malformed inputs always return a
//! typed [`FrseError`] rather than panicking or causing unbounded allocations.
//!
//! All serialization flows through [`WireSink`], implemented by both `Vec<u8>` and
//! [`CountingSink`], so exact wire-size accounting can never drift from `to_bytes()`.

use std::ops::{Range, RangeInclusive};

use crate::errors::FrseError;
use crate::util::bitmap::BYTE_BIT_MASK;
use crate::util::{f64_to_usize, low_u32, narrow, u64_to_usize};

/// Number of integers per packed FOR mini-block group (`64`, matching `MINI_BLOCK_ROWS` and
/// `BITMAP_WORD_BITS`).
pub(crate) const PACKED_GROUP_SIZE: usize = 64;

/// Byte length of the `payload_len: u32 LE` header that precedes the groups of a packed array
/// holding more than [`PACKED_GROUP_SIZE`] values.
const PACKED_PAYLOAD_LEN_BYTES: usize = size_of::<u32>();

/// Special `bit_width` tag (`62`, out of range of dense `0..=32`) indicating a run of `k >= 2`
/// consecutive constant (`bit_width == 0`) groups sharing the same `value_min`.
const CONSTANT_RUN_BIT_WIDTH_TAG: u8 = 62;

/// Special `bit_width` tag (`63`, out of range of dense `0..=32`) indicating a Sparse FOR
/// mini-block.
const SPARSE_GROUP_BIT_WIDTH_TAG: u8 = 63;

/// Exact unsigned LEB128 wire byte count for `value` (`1..=5` bytes).
#[inline]
#[must_use]
pub(crate) const fn varint_u32_len(value: u32) -> usize {
    if value < (1 << 7) {
        1
    } else if value < (1 << 14) {
        2
    } else if value < (1 << 21) {
        3
    } else if value < (1 << 28) {
        4
    } else {
        5
    }
}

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

    /// Write an unsigned `u32` in canonical LEB128 varint encoding (`1..=5` bytes).
    #[inline]
    fn write_varint_u32(&mut self, mut value: u32) {
        while value >= 0x80 {
            self.push_byte(narrow::<u8, _>(value & 0x7F) | 0x80);
            value >>= 7;
        }
        self.push_byte(narrow(value));
    }

    /// Reserve 4 bytes for a little-endian `u32` that will be filled in later via
    /// [`Self::patch_u32_le`].
    ///
    /// # Panics
    ///
    /// Panics on sinks that do not support random-access patching (counting sinks check
    /// [`Self::is_counting`] first; streaming sinks like `SipHasher24` are only used for
    /// flat writers such as `SymbolTable::write_wire`).
    #[inline]
    fn reserve_u32_le(&mut self) -> usize {
        unreachable!("reserve_u32_le is only valid on a patchable WireSink such as Vec<u8>");
    }

    /// Overwrite the 4-byte little-endian `u32` previously reserved at `pos` by
    /// [`Self::reserve_u32_le`].
    ///
    /// # Panics
    ///
    /// Panics on sinks that do not support patching, or if `pos` is out of bounds.
    #[inline]
    fn patch_u32_le(&mut self, _pos: usize, _value: u32) {
        unreachable!("patch_u32_le is only valid on a patchable WireSink such as Vec<u8>");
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

    #[inline]
    fn reserve_u32_le(&mut self) -> usize {
        let pos = self.len();
        self.extend_from_slice(&[0u8; size_of::<u32>()]);
        pos
    }

    #[inline]
    fn patch_u32_le(&mut self, pos: usize, value: u32) {
        self[pos..pos + size_of::<u32>()].copy_from_slice(&value.to_le_bytes());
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
    pub(crate) fn ensure_remaining(&self, len: usize) -> Result<(), FrseError> {
        let Some(end) = self.position().checked_add(len) else {
            return Err(FrseError::CorruptBlock {
                detail: "wire offset overflow",
            });
        };
        if end > self.bytes.len() {
            return Err(FrseError::Truncated {
                expected: end as u64,
                actual: self.bytes.len() as u64,
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], FrseError> {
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
    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], FrseError> {
        let slice = self.read_bytes(N)?;
        let mut array = [0u8; N];
        array.copy_from_slice(slice);
        Ok(array)
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8, FrseError> {
        let [byte] = self.read_array::<1>()?;
        Ok(byte)
    }

    #[inline]
    pub(crate) fn read_u16_le(&mut self) -> Result<u16, FrseError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub(crate) fn read_u32_le(&mut self) -> Result<u32, FrseError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub(crate) fn read_u64_le(&mut self) -> Result<u64, FrseError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Read a canonical unsigned LEB128 `u32` varint (`1..=5` bytes), rejecting overlong
    /// encodings and 32-bit overflow.
    #[inline]
    pub(crate) fn read_varint_u32(&mut self) -> Result<u32, FrseError> {
        let first = self.read_u8()?;
        if first < 0x80 {
            return Ok(u32::from(first));
        }
        let mut value = u32::from(first & 0x7F);
        let mut shift = 7u32;
        loop {
            let byte = self.read_u8()?;
            if shift == 28 {
                if byte == 0 || byte > 0x0F {
                    return Err(FrseError::CorruptBlock {
                        detail: "invalid or overflowing varint u32",
                    });
                }
                return Ok(value | (u32::from(byte) << 28));
            }
            if byte < 0x80 {
                if byte == 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "non-canonical overlong varint u32",
                    });
                }
                return Ok(value | (u32::from(byte) << shift));
            }
            value |= u32::from(byte & 0x7F) << shift;
            shift += 7;
        }
    }

    /// Ensure all bytes in the input buffer have been consumed.
    #[inline]
    pub(crate) fn finish(self) -> Result<(), FrseError> {
        let remaining = self.remaining();
        if remaining != 0 {
            return Err(FrseError::TrailingBytes {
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
    /// Statistics of one group of `1..=PACKED_GROUP_SIZE` values.
    #[inline]
    fn of(values: &[u32]) -> Self {
        assert!(
            (1..=PACKED_GROUP_SIZE).contains(&values.len()),
            "a packed group holds 1..=PACKED_GROUP_SIZE values"
        );
        let mut value_min = values[0];
        let mut value_max = values[0];
        for &value in &values[1..] {
            value_min = value_min.min(value);
            value_max = value_max.max(value);
        }
        let exception_count = if value_min == value_max {
            0
        } else {
            values.iter().filter(|&&value| value != value_min).count()
        };
        Self {
            value_min,
            value_max,
            exception_count: narrow(exception_count),
        }
    }

    /// Exact canonical wire bytes (dense OR sparse, whichever is strictly smaller) of a group of
    /// `group_len` values with these statistics.
    #[inline]
    #[must_use]
    const fn wire_len(self, group_len: usize) -> usize {
        let (value_min, value_max) = (self.value_min, self.value_max);
        let exception_count = self.exception_count as usize;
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
        // The tier starts strictly inside the range (`value_min < low <= value_max`).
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

/// Values a packed array stores, handed to the writers and estimators one group at a time as
/// `u32`s, so the `u32`, `u16`, and length-of-offsets forms share one code path.
trait PackedValues {
    /// Number of values.
    fn count(&self) -> usize;

    /// Values `range` (at most one group), borrowed when already `u32`s, else written into
    /// `scratch`.
    fn group<'s>(
        &'s self,
        range: Range<usize>,
        scratch: &'s mut [u32; PACKED_GROUP_SIZE],
    ) -> &'s [u32];
}

impl PackedValues for [u32] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn group<'s>(&'s self, range: Range<usize>, _: &'s mut [u32; PACKED_GROUP_SIZE]) -> &'s [u32] {
        &self[range]
    }
}

impl PackedValues for [u16] {
    #[inline]
    fn count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn group<'s>(
        &'s self,
        range: Range<usize>,
        scratch: &'s mut [u32; PACKED_GROUP_SIZE],
    ) -> &'s [u32] {
        let group = &mut scratch[..range.len()];
        for (target, &value) in group.iter_mut().zip(&self[range]) {
            *target = u32::from(value);
        }
        group
    }
}

/// Element lengths (`offsets[i + 1] - offsets[i]`) of a prefix-sum offsets array.
struct PackedLens<'a> {
    prefix_offsets: &'a [u32],
}

impl<'a> PackedLens<'a> {
    fn new(prefix_offsets: &'a [u32]) -> Self {
        assert!(
            !prefix_offsets.is_empty(),
            "a prefix-sum offsets array starts with offsets[0]"
        );
        Self { prefix_offsets }
    }
}

impl PackedValues for PackedLens<'_> {
    #[inline]
    fn count(&self) -> usize {
        self.prefix_offsets.len() - 1
    }

    #[inline]
    fn group<'s>(
        &'s self,
        range: Range<usize>,
        scratch: &'s mut [u32; PACKED_GROUP_SIZE],
    ) -> &'s [u32] {
        let group = &mut scratch[..range.len()];
        for (target, pair) in group
            .iter_mut()
            .zip(self.prefix_offsets[range.start..=range.end].windows(2))
        {
            *target = pair[1] - pair[0];
        }
        group
    }
}

/// Value ranges of the consecutive groups of a `count`-value packed array.
fn group_ranges(count: usize) -> impl Iterator<Item = Range<usize>> {
    (0..count)
        .step_by(PACKED_GROUP_SIZE)
        .map(move |start| start..count.min(start + PACKED_GROUP_SIZE))
}

/// Exact `PackedU32` wire byte count written by [`write_packed_u32_slice`] for `values`.
#[must_use]
pub(crate) fn packed_u32_slice_wire_len(values: &[u32]) -> usize {
    packed_wire_len(values)
}

/// Exact `PackedU32` wire byte count written by [`write_packed_u32_lens`] for `offsets`.
#[must_use]
pub(crate) fn packed_u32_lens_wire_len(prefix_offsets: &[u32]) -> usize {
    packed_wire_len(&PackedLens::new(prefix_offsets))
}

/// Exact wire byte count [`write_packed`] writes for `values`.
fn packed_wire_len(values: &(impl PackedValues + ?Sized)) -> usize {
    let mut sink = CountingSink::default();
    write_packed(values, &mut sink);
    u64_to_usize(sink.written_bytes())
}

/// Estimate full-block `PackedU32` wire bytes for `full_count` lengths extrapolated from a sample
/// prefix-sum `sample_offsets` array (exact when `sample_offsets.len() == full_count + 1`).
#[must_use]
pub(crate) fn estimate_packed_u32_lens_scaled(sample_offsets: &[u32], full_count: usize) -> usize {
    estimate_packed_scaled(&PackedLens::new(sample_offsets), full_count)
}

/// Estimate full-block `PackedU32` wire bytes for `full_count` values extrapolated from a sample
/// slice (exact when `sample_values.len() == full_count`).
#[must_use]
pub(crate) fn estimate_packed_u32_slice_scaled(sample_values: &[u32], full_count: usize) -> usize {
    estimate_packed_scaled(sample_values, full_count)
}

/// Estimate the packed wire bytes of `full_count` values from a `sample` of them (exact when the
/// sample is the whole array): each sample group is resized to a full-block group, keeping its
/// value range and exception fraction, and the average group size is scaled to `full_count`.
fn estimate_packed_scaled(sample: &(impl PackedValues + ?Sized), full_count: usize) -> usize {
    let sample_count = sample.count();
    if full_count == 0 {
        return 0;
    }
    if sample_count == full_count {
        return packed_wire_len(sample);
    }
    if sample_count == 0 {
        return estimate_packed_u32_range(full_count, 0..=0);
    }
    let mut scratch = [0u32; PACKED_GROUP_SIZE];
    let mut total_group_bytes = 0usize;
    let mut group_count = 0usize;
    for range in group_ranges(sample_count) {
        let group = sample.group(range, &mut scratch);
        let stats = GroupStats::of(group);
        let target_len = if full_count > PACKED_GROUP_SIZE {
            PACKED_GROUP_SIZE
        } else {
            group.len()
        };
        let projected_exception_count = if target_len == group.len() {
            stats.exception_count
        } else {
            narrow(
                (stats.exception_count as usize * target_len)
                    .div_ceil(group.len())
                    .min(target_len),
            )
        };
        total_group_bytes += GroupStats {
            exception_count: projected_exception_count,
            ..stats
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

/// Exact unsigned LEB128 wire byte count for a `usize` guaranteed `<= u32::MAX`.
#[inline]
const fn varint_usize_len(value: usize) -> usize {
    if value < (1 << 7) {
        1
    } else if value < (1 << 14) {
        2
    } else if value < (1 << 21) {
        3
    } else if value < (1 << 28) {
        4
    } else {
        5
    }
}

/// Whether a run of `run_groups` consecutive constant (`bit_width == 0`) groups with the same
/// `value_min` (encoded in `value_min_code`) must use `CONSTANT_RUN_BIT_WIDTH_TAG`: the writer
/// chooses a constant run iff it is strictly smaller than writing `run_groups` separate constant
/// groups.
#[inline]
const fn constant_run_is_canonical(value_min_code: u8, run_groups: usize) -> bool {
    if run_groups < 2 || run_groups - 2 > u32::MAX as usize {
        return false;
    }
    let single = 1 + value_min_code_bytes(value_min_code);
    let run_wire = single + varint_usize_len(run_groups - 2);
    run_wire < run_groups * single
}

/// Exact canonical wire bytes of `run_groups` (`>= 1`) consecutive constant groups sharing
/// `value_min`.
#[inline]
const fn const_run_wire_len(value_min: u32, run_groups: usize) -> usize {
    let code = value_min_code_of(value_min);
    let single = 1 + value_min_code_bytes(code);
    if constant_run_is_canonical(code, run_groups) {
        single + varint_usize_len(run_groups - 2)
    } else {
        run_groups * single
    }
}

/// Write `value_min` using its canonical 2-bit `value_min_code`.
#[inline]
fn write_value_min(value_min: u32, value_min_code: u8, out: &mut impl WireSink) {
    match value_min_code {
        0 => {}
        1 => out.push_byte(narrow(value_min)),
        2 => out.write_u16_le(narrow(value_min)),
        _ => out.write_u32_le(value_min),
    }
}

/// Write `run_groups` (`>= 1`) consecutive constant groups sharing `value_min` in canonical form.
fn write_const_run(value_min: u32, run_groups: usize, out: &mut impl WireSink) {
    let code = value_min_code_of(value_min);
    if constant_run_is_canonical(code, run_groups) {
        out.push_byte((code << 6) | CONSTANT_RUN_BIT_WIDTH_TAG);
        write_value_min(value_min, code, out);
        out.write_varint_u32(narrow(run_groups - 2));
    } else {
        let header = code << 6;
        for _ in 0..run_groups {
            out.push_byte(header);
            write_value_min(value_min, code, out);
        }
    }
}

/// Write a single canonical FOR mini-block group (`1 <= count <= 64`) from `values`,
/// automatically selecting Sparse FOR whenever it is strictly smaller than Dense FOR.
fn write_packed_group(values: &[u32], out: &mut impl WireSink) {
    let count = values.len();
    let stats = GroupStats::of(values);
    let GroupStats {
        value_min,
        value_max,
        ..
    } = stats;
    let bit_width: u8 = narrow(delta_bit_width(value_max - value_min));
    assert!(bit_width <= 32, "a u32 delta needs at most 32 bits");
    let value_min_code = value_min_code_of(value_min);
    let start = out.written_bytes();

    let use_sparse =
        sparse_is_canonical(count, stats.exception_count as usize, u32::from(bit_width));

    let header = (value_min_code << 6)
        | if use_sparse {
            SPARSE_GROUP_BIT_WIDTH_TAG
        } else {
            bit_width
        };
    out.push_byte(header);
    write_value_min(value_min, value_min_code, out);
    if use_sparse {
        let mut exception_indices = [0u8; PACKED_GROUP_SIZE];
        let mut exception_deltas = [0u32; PACKED_GROUP_SIZE];
        let mut exception_count = 0usize;
        for (lane, &value) in values.iter().enumerate() {
            if value != value_min {
                exception_indices[exception_count] = narrow(lane);
                exception_deltas[exception_count] = value - value_min;
                exception_count += 1;
            }
        }
        assert_eq!(
            exception_count, stats.exception_count as usize,
            "every value other than the minimum is an exception"
        );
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
        stats.wire_len(count) as u64,
        "the written group matches the size the counting sink reports"
    );
}

/// Write a slice of `u32` values using the canonical 64-element FOR mini-block format.
pub(crate) fn write_packed_u32_slice(values: &[u32], out: &mut impl WireSink) {
    write_packed(values, out);
}

/// Write a slice of `u16` values using the canonical 64-element FOR mini-block format.
pub(crate) fn write_packed_u16_slice(values: &[u16], out: &mut impl WireSink) {
    write_packed(values, out);
}

/// Write prefix-sum offsets as 64-element FOR mini-block element lengths
/// (`offsets[i+1] - offsets[i]`).
pub(crate) fn write_packed_u32_lens(prefix_offsets: &[u32], out: &mut impl WireSink) {
    write_packed(&PackedLens::new(prefix_offsets), out);
}

/// Exact payload byte length (excluding `payload_len` header) for a `count`-element packed array.
fn count_packed_payload_len(values: &(impl PackedValues + ?Sized), count: usize) -> usize {
    let mut scratch = [0u32; PACKED_GROUP_SIZE];
    let mut payload_len = 0usize;
    let mut pending_const: Option<(u32, usize)> = None;
    for range in group_ranges(count) {
        let group = values.group(range, &mut scratch);
        let stats = GroupStats::of(group);
        if stats.value_min == stats.value_max {
            if let Some((prev_val, run)) = pending_const {
                if prev_val == stats.value_min {
                    pending_const = Some((prev_val, run + 1));
                    continue;
                }
                payload_len += const_run_wire_len(prev_val, run);
            }
            pending_const = Some((stats.value_min, 1));
        } else {
            if let Some((prev_val, run)) = pending_const.take() {
                payload_len += const_run_wire_len(prev_val, run);
            }
            payload_len += stats.wire_len(group.len());
        }
    }
    if let Some((prev_val, run)) = pending_const {
        payload_len += const_run_wire_len(prev_val, run);
    }
    payload_len
}

/// Write `values` as one canonical packed array: nothing for zero values, one bare group for up to
/// [`PACKED_GROUP_SIZE`] values, else the `payload_len` header and the groups.
///
/// Counting sinks run only the sizing pass; patchable sinks (`Vec<u8>`) write all groups in a
/// single pass and patch `payload_len` afterwards.
fn write_packed(values: &(impl PackedValues + ?Sized), out: &mut impl WireSink) {
    let count = values.count();
    if count == 0 {
        return;
    }
    let header_len = if count > PACKED_GROUP_SIZE {
        PACKED_PAYLOAD_LEN_BYTES
    } else {
        0
    };
    if out.is_counting() {
        out.skip_bytes(header_len + count_packed_payload_len(values, count));
        return;
    }
    let mut scratch = [0u32; PACKED_GROUP_SIZE];
    if header_len == 0 {
        write_packed_group(values.group(0..count, &mut scratch), out);
        return;
    }
    let len_pos = out.reserve_u32_le();
    let payload_start = out.written_bytes();
    let mut pending_const: Option<(u32, usize)> = None;
    for range in group_ranges(count) {
        let group = values.group(range, &mut scratch);
        let stats = GroupStats::of(group);
        if stats.value_min == stats.value_max {
            if let Some((prev_val, run)) = pending_const {
                if prev_val == stats.value_min {
                    pending_const = Some((prev_val, run + 1));
                    continue;
                }
                write_const_run(prev_val, run, out);
            }
            pending_const = Some((stats.value_min, 1));
        } else {
            if let Some((prev_val, run)) = pending_const.take() {
                write_const_run(prev_val, run, out);
            }
            write_packed_group(group, out);
        }
    }
    if let Some((prev_val, run)) = pending_const {
        write_const_run(prev_val, run, out);
    }
    let payload_len = out.written_bytes() - payload_start;
    let payload_len_u32 =
        u32::try_from(payload_len).expect("block limits keep a packed array payload under 4 GiB");
    out.patch_u32_le(len_pos, payload_len_u32);
}

/// Parsed single FOR mini-block group header (or constant-group run) and borrowed delta slice.
struct ParsedGroup<'a> {
    value_min: u32,
    bit_width: u8,
    /// Number of consecutive groups covered (`1` for dense/sparse/single-constant, `>= 2` for a
    /// `CONSTANT_RUN_BIT_WIDTH_TAG` run).
    run_groups: usize,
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
) -> Result<u32, FrseError> {
    match value_min_code {
        0 => Ok(0u32),
        1 => {
            let value = u32::from(reader.read_u8()?);
            if value == 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical packed integer base width",
                });
            }
            Ok(value)
        }
        2 => {
            let value = u32::from(reader.read_u16_le()?);
            if value < 256 {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical packed integer base width",
                });
            }
            Ok(value)
        }
        _ => {
            if width == PackedWidth::U16 {
                return Err(FrseError::CorruptBlock {
                    detail: "packed u16 base width out of range",
                });
            }
            let value = reader.read_u32_le()?;
            if value < 65_536 {
                return Err(FrseError::CorruptBlock {
                    detail: "non-canonical packed integer base width",
                });
            }
            Ok(value)
        }
    }
}

/// Parse a single FOR mini-block group header (dense, sparse, or constant run) from `reader` and
/// validate structural bounds, canonical `value_min_code`, `bit_width <= width.bit_width_max()`,
/// and canonical sparse-vs-dense / constant-run choice.
#[inline]
fn parse_group<'a>(
    reader: &mut WireReader<'a>,
    group_len: usize,
    remaining_groups: usize,
    width: PackedWidth,
) -> Result<ParsedGroup<'a>, FrseError> {
    let bit_width_max = width.bit_width_max();
    let header = reader.read_u8()?;
    let bit_width_field = header & 0x3F;
    let value_min_code = header >> 6;
    if bit_width_field == CONSTANT_RUN_BIT_WIDTH_TAG {
        let value_min = read_canonical_value_min(reader, value_min_code, width)?;
        let run_minus_2 = reader.read_varint_u32()? as usize;
        let Some(run_groups) = run_minus_2.checked_add(2) else {
            return Err(FrseError::CorruptBlock {
                detail: "packed integer constant run length overflow",
            });
        };
        if !constant_run_is_canonical(value_min_code, run_groups) || run_groups > remaining_groups {
            return Err(FrseError::CorruptBlock {
                detail: "invalid or non-canonical packed integer constant run",
            });
        }
        return Ok(ParsedGroup {
            value_min,
            bit_width: 0,
            run_groups,
            sparse_indices: None,
            packed: &[],
        });
    }
    if bit_width_field == SPARSE_GROUP_BIT_WIDTH_TAG {
        let value_min = read_canonical_value_min(reader, value_min_code, width)?;
        let exception_count = usize::from(reader.read_u8()?);
        let bit_width = reader.read_u8()?;
        if bit_width > bit_width_max {
            return Err(FrseError::CorruptBlock {
                detail: "invalid sparse packed integer group header",
            });
        }
        if !sparse_is_canonical(group_len, exception_count, u32::from(bit_width)) {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical sparse packed integer group",
            });
        }
        let sparse_indices = reader.read_bytes(exception_count)?;
        let packed_bytes = (exception_count * usize::from(bit_width)).div_ceil(8);
        let packed = reader.read_bytes(packed_bytes)?;
        return Ok(ParsedGroup {
            value_min,
            bit_width,
            run_groups: 1,
            sparse_indices: Some(sparse_indices),
            packed,
        });
    }
    if bit_width_field > bit_width_max {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer bit_width out of range",
        });
    }
    let value_min = read_canonical_value_min(reader, value_min_code, width)?;
    let packed_bytes = (group_len * usize::from(bit_width_field)).div_ceil(8);
    let packed = reader.read_bytes(packed_bytes)?;
    Ok(ParsedGroup {
        value_min,
        bit_width: bit_width_field,
        run_groups: 1,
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
) -> Result<(bool, u32), FrseError> {
    let total_bits = count * usize::from(bit_width);
    assert_eq!(
        packed.len(),
        total_bits.div_ceil(8),
        "parse_group borrows exactly ceil(count * bit_width / 8) packed bytes"
    );
    let tail_bits: u32 = narrow(total_bits & BYTE_BIT_MASK);
    // `tail_bits != 0` means `total_bits > 0`, so the short-circuit guards the last-byte index.
    if tail_bits != 0 && packed[packed.len() - 1] >> tail_bits != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer group has non-zero padding bits",
        });
    }
    let out = &mut deltas[..count];
    match bit_width {
        1 => unpack_deltas_1bit(packed, out),
        2 => unpack_deltas_2bit(packed, out),
        3 => unpack_deltas_octet::<3>(packed, out),
        4 => unpack_deltas_4bit(packed, out),
        5 => unpack_deltas_octet::<5>(packed, out),
        6 => unpack_deltas_octet::<6>(packed, out),
        7 => unpack_deltas_octet::<7>(packed, out),
        8 => {
            for (target, &byte) in out.iter_mut().zip(packed.iter()) {
                *target = u32::from(byte);
            }
        }
        16 => {
            for (target, chunk) in out.iter_mut().zip(packed.as_chunks::<2>().0.iter()) {
                *target = u32::from(u16::from_le_bytes(*chunk));
            }
        }
        32 => {
            for (target, chunk) in out.iter_mut().zip(packed.as_chunks::<4>().0.iter()) {
                *target = u32::from_le_bytes(*chunk);
            }
        }
        _ => unpack_deltas_bit_packed(packed, bit_width, out),
    }
    let mut delta_min = u32::MAX;
    let mut delta_max = 0u32;
    for &delta in out.iter() {
        delta_min = delta_min.min(delta);
        delta_max = delta_max.max(delta);
    }
    Ok((delta_min == 0, delta_max))
}

#[inline]
fn unpack_deltas_1bit(packed: &[u8], out: &mut [u32]) {
    let (chunks, tail) = out.as_chunks_mut::<8>();
    for (chunk, &byte) in chunks.iter_mut().zip(packed.iter()) {
        chunk[0] = u32::from(byte & 1);
        chunk[1] = u32::from((byte >> 1) & 1);
        chunk[2] = u32::from((byte >> 2) & 1);
        chunk[3] = u32::from((byte >> 3) & 1);
        chunk[4] = u32::from((byte >> 4) & 1);
        chunk[5] = u32::from((byte >> 5) & 1);
        chunk[6] = u32::from((byte >> 6) & 1);
        chunk[7] = u32::from(byte >> 7);
    }
    if !tail.is_empty() {
        let mut byte = packed[chunks.len()];
        for slot in tail {
            *slot = u32::from(byte & 1);
            byte >>= 1;
        }
    }
}

#[inline]
fn unpack_deltas_2bit(packed: &[u8], out: &mut [u32]) {
    let (chunks, tail) = out.as_chunks_mut::<4>();
    for (chunk, &byte) in chunks.iter_mut().zip(packed.iter()) {
        chunk[0] = u32::from(byte & 0x03);
        chunk[1] = u32::from((byte >> 2) & 0x03);
        chunk[2] = u32::from((byte >> 4) & 0x03);
        chunk[3] = u32::from(byte >> 6);
    }
    if !tail.is_empty() {
        let mut byte = packed[chunks.len()];
        for slot in tail {
            *slot = u32::from(byte & 0x03);
            byte >>= 2;
        }
    }
}

#[inline]
fn unpack_deltas_4bit(packed: &[u8], out: &mut [u32]) {
    let (chunks, tail) = out.as_chunks_mut::<2>();
    for (chunk, &byte) in chunks.iter_mut().zip(packed.iter()) {
        chunk[0] = u32::from(byte & 0x0F);
        chunk[1] = u32::from(byte >> 4);
    }
    if let [last] = tail {
        *last = u32::from(packed[chunks.len()] & 0x0F);
    }
}

/// Unpack `out.len()` (`<= 64`) `W`-bit deltas (`W` in `{3, 5, 6, 7}`) eight lanes per 64-bit load.
#[inline]
fn unpack_deltas_octet<const W: usize>(packed: &[u8], out: &mut [u32]) {
    const {
        assert!(W >= 1 && W <= 7, "octet unpack handles 1..=7 bit widths");
    }
    let mask = (1u64 << W) - 1;
    let mut padded = [0u8; PACKED_GROUP_SIZE];
    padded[..packed.len()].copy_from_slice(packed);
    let (chunks, tail) = out.as_chunks_mut::<8>();
    for (octet_idx, chunk) in chunks.iter_mut().enumerate() {
        let byte_offset = octet_idx * W;
        let word = u64::from_le_bytes(
            *padded[byte_offset..]
                .first_chunk::<8>()
                .expect("count <= 64 and W <= 7 keeps every octet + 8 bytes within 64B"),
        );
        chunk[0] = low_u32(word & mask);
        chunk[1] = low_u32((word >> W) & mask);
        chunk[2] = low_u32((word >> (W * 2)) & mask);
        chunk[3] = low_u32((word >> (W * 3)) & mask);
        chunk[4] = low_u32((word >> (W * 4)) & mask);
        chunk[5] = low_u32((word >> (W * 5)) & mask);
        chunk[6] = low_u32((word >> (W * 6)) & mask);
        chunk[7] = low_u32((word >> (W * 7)) & mask);
    }
    if !tail.is_empty() {
        let byte_offset = chunks.len() * W;
        let mut word = u64::from_le_bytes(
            *padded[byte_offset..]
                .first_chunk::<8>()
                .expect("tail octet + 8 bytes fits within 64B"),
        );
        for slot in tail {
            *slot = low_u32(word & mask);
            word >>= W;
        }
    }
}

#[inline]
fn unpack_deltas_bit_packed(packed: &[u8], bit_width: u8, deltas: &mut [u32]) {
    let bit_width_usize = usize::from(bit_width);
    let mask = (1u64 << u32::from(bit_width)) - 1;
    let tail_start = packed.len().saturating_sub(8);
    let mut tail_bytes = [0u8; 8];
    let tail_slice = &packed[tail_start..];
    tail_bytes[..tail_slice.len()].copy_from_slice(tail_slice);
    let tail_word = u64::from_le_bytes(tail_bytes);
    let mut bit_pos = 0usize;
    for target in deltas {
        let byte_index = bit_pos >> 3;
        let delta: u32 = if byte_index + 8 <= packed.len() {
            let word = u64::from_le_bytes(
                packed[byte_index..byte_index + 8]
                    .try_into()
                    .expect("byte_index + 8 <= packed.len() guarantees an 8-byte window"),
            );
            narrow((word >> (bit_pos & BYTE_BIT_MASK)) & mask)
        } else {
            let rel_shift = bit_pos - (tail_start << 3);
            narrow((tail_word >> rel_shift) & mask)
        };
        bit_pos += bit_width_usize;
        *target = delta;
    }
}

/// Check a packed group's widest delta `delta_max`: it must use the top bit of `bit_width`
/// (minimal width; `width_detail` names the group kind in the error), and `value_min + delta_max`
/// must fit `width`.
fn check_group_delta_max(
    value_min: u32,
    bit_width: u8,
    delta_max: u32,
    width: PackedWidth,
    width_detail: &'static str,
) -> Result<(), FrseError> {
    if (delta_max >> (u32::from(bit_width) - 1)) == 0 {
        return Err(FrseError::CorruptBlock {
            detail: width_detail,
        });
    }
    let Some(group_max) = value_min.checked_add(delta_max) else {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer value overflow",
        });
    };
    if group_max > width.value_max() {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer value exceeds type range",
        });
    }
    Ok(())
}

/// Unpack and canonically validate one FOR mini-block group (`1 <= group_len <= 64`) into
/// `out[..group_len]`.
fn unpack_group_checked(
    group: ParsedGroup<'_>,
    group_len: usize,
    width: PackedWidth,
    out: &mut [u32; PACKED_GROUP_SIZE],
) -> Result<(), FrseError> {
    let ParsedGroup {
        value_min,
        bit_width,
        sparse_indices,
        packed,
        ..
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
        // Canonical exceptions differ from the base value, and their widest delta uses the top bit.
        if has_zero {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical sparse packed integer group: zero exception delta",
            });
        }
        check_group_delta_max(
            value_min,
            bit_width,
            delta_max,
            width,
            "non-canonical sparse packed integer group: width not minimal",
        )?;
        out[..group_len].fill(value_min);
        let mut previous_index: Option<usize> = None;
        for (position, &raw_index) in indices.iter().enumerate() {
            let lane = usize::from(raw_index);
            if lane >= group_len {
                return Err(FrseError::CorruptBlock {
                    detail: "sparse packed integer index out of bounds",
                });
            }
            if previous_index.is_some_and(|previous| lane <= previous) {
                return Err(FrseError::CorruptBlock {
                    detail: "sparse packed integer indices not strictly ascending",
                });
            }
            previous_index = Some(lane);
            out[lane] = value_min + exception_deltas[position];
        }
        return Ok(());
    }

    let (has_zero, delta_max) = unpack_deltas_checked(packed, group_len, bit_width, out)?;
    // A canonical group's base is its minimum (some delta is zero), and its widest delta uses the
    // top bit.
    if !has_zero {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical packed integer group: base is not the minimum",
        });
    }
    check_group_delta_max(
        value_min,
        bit_width,
        delta_max,
        width,
        "non-canonical packed integer group: width not minimal",
    )?;
    if value_min != 0 {
        for slot in &mut out[..group_len] {
            *slot += value_min;
        }
    }
    Ok(())
}

/// Read the raw payload slice covering all groups of a `PackedU32`/`PackedU16` array in `O(1)`,
/// validating non-empty payload and buffer bounds **before** any allocation.
fn borrow_packed_groups_raw<'a>(
    reader: &mut WireReader<'a>,
    count: usize,
    width: PackedWidth,
) -> Result<&'a [u8], FrseError> {
    if count == 0 {
        return Ok(&[]);
    }
    if count <= PACKED_GROUP_SIZE {
        let start = reader.position();
        // Validate and skip the group (`?` propagates bad input); the caller borrows its bytes.
        let _ = parse_group(reader, count, 1, width)?;
        return Ok(reader.slice_from(start));
    }
    let payload_len = reader.read_u32_le()? as usize;
    if payload_len == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer payload too short for group count",
        });
    }
    reader.read_bytes(payload_len)
}

/// Zero-copy borrowed view over a serialized `PackedU32` wire array (`O(1)` open, zero allocation
/// for `sum()`/`unpack_into()`/`for_each_group()`, and optional `O(G)` [`Self::group_offsets`]
/// indexing for `O(1)` group-level random access via [`Self::unpack_group_at`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BorrowedPackedU32<'a> {
    count: u32,
    raw: &'a [u8],
}

impl<'a> BorrowedPackedU32<'a> {
    /// Borrow a `PackedU32` array of `count` elements from `reader` in strict `O(1)` time.
    pub(crate) fn borrow(reader: &mut WireReader<'a>, count: u32) -> Result<Self, FrseError> {
        let raw = borrow_packed_groups_raw(reader, count as usize, PackedWidth::U32)?;
        Ok(Self { count, raw })
    }

    /// Number of elements, widened once for indexing.
    #[inline(always)]
    const fn len(&self) -> usize {
        self.count as usize
    }

    /// Compute the exact `u32` sum of all elements with **zero heap allocation**, checking for
    /// truncation, structural corruption, and 32-bit overflow.
    pub(crate) fn sum(&self) -> Result<u32, FrseError> {
        if self.count == 0 {
            return Ok(0);
        }
        let mut reader = WireReader::new(self.raw);
        let mut total = 0u32;
        let mut remaining = self.len();
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
        while remaining > 0 {
            let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
            let group_len = remaining.min(PACKED_GROUP_SIZE);
            let group = parse_group(&mut reader, group_len, remaining_groups, PackedWidth::U32)?;
            if group.bit_width == 0 {
                let run_elems = remaining.min(group.run_groups * PACKED_GROUP_SIZE);
                let group_sum = group.value_min.checked_mul(narrow(run_elems)).ok_or(
                    FrseError::CorruptBlock {
                        detail: "compact length prefix-sum overflow",
                    },
                )?;
                total = total
                    .checked_add(group_sum)
                    .ok_or(FrseError::CorruptBlock {
                        detail: "compact length prefix-sum overflow",
                    })?;
                remaining -= run_elems;
            } else {
                unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
                for &value in &group_buffer[..group_len] {
                    total = total.checked_add(value).ok_or(FrseError::CorruptBlock {
                        detail: "compact length prefix-sum overflow",
                    })?;
                }
                remaining -= group_len;
            }
        }
        reader.finish()?;
        Ok(total)
    }

    /// Stream every group's unpacked values into `visit` with **zero heap allocation**.
    pub(crate) fn for_each_group(&self, mut visit: impl FnMut(&[u32])) -> Result<(), FrseError> {
        try_for_each_packed_group(self.raw, self.len(), PackedWidth::U32, |group| {
            visit(group);
            Ok(())
        })
    }

    /// Unpack all elements into `out[..self.count]` with **zero heap allocation**, checking
    /// truncation and canonical encoding.
    pub(crate) fn unpack_into(&self, out: &mut [u32]) -> Result<(), FrseError> {
        assert!(
            out.len() >= self.len(),
            "callers provide an output slice of at least self.count elements"
        );
        let mut offset = 0usize;
        self.for_each_group(|group| {
            let end = offset + group.len();
            out[offset..end].copy_from_slice(group);
            offset = end;
        })?;
        assert_eq!(offset, self.len(), "for_each_group visits every element");
        Ok(())
    }

    /// Unpack only the first `prefix_len` (`<= self.len()`) elements into `out`, stopping as soon
    /// as `prefix_len` elements have been decoded.
    pub(crate) fn unpack_prefix_into(
        &self,
        prefix_len: usize,
        out: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        assert!(
            prefix_len <= self.len(),
            "prefix_len must not exceed packed element count"
        );
        out.clear();
        if prefix_len == 0 {
            return Ok(());
        }
        out.reserve(prefix_len);
        let mut reader = WireReader::new(self.raw);
        let mut remaining = self.len();
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
        while remaining > 0 {
            let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
            let group_len = remaining.min(PACKED_GROUP_SIZE);
            let group = parse_group(&mut reader, group_len, remaining_groups, PackedWidth::U32)?;
            if group.bit_width == 0 {
                let run_elems = remaining.min(group.run_groups * PACKED_GROUP_SIZE);
                let take = run_elems.min(prefix_len - out.len());
                out.extend(std::iter::repeat_n(group.value_min, take));
                if out.len() == prefix_len {
                    return Ok(());
                }
                remaining -= run_elems;
            } else {
                unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
                let take = group_len.min(prefix_len - out.len());
                out.extend_from_slice(&group_buffer[..take]);
                if out.len() == prefix_len {
                    return Ok(());
                }
                remaining -= group_len;
            }
        }
        Ok(())
    }

    /// Collect `(byte_offset, len)` spans for strictly ascending `sorted_indices` (all
    /// `< self.len()`) by summing lengths only up to `sorted_indices.last()`, returning the
    /// exclusive end byte offset of the last requested element.
    pub(crate) fn collect_spans_at(
        &self,
        sorted_indices: &[u32],
        out_spans: &mut Vec<(u32, u32)>,
    ) -> Result<u32, FrseError> {
        out_spans.clear();
        if sorted_indices.is_empty() {
            return Ok(0);
        }
        out_spans.reserve(sorted_indices.len());
        let mut reader = WireReader::new(self.raw);
        let mut remaining = self.len();
        let mut elem_base = 0usize;
        let mut running_offset = 0usize;
        let mut uid_idx = 0usize;
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
        while remaining > 0 {
            let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
            let group_len = remaining.min(PACKED_GROUP_SIZE);
            let group = parse_group(&mut reader, group_len, remaining_groups, PackedWidth::U32)?;
            if group.bit_width == 0 {
                let run_elems = remaining.min(group.run_groups * PACKED_GROUP_SIZE);
                let step = group.value_min as usize;
                let run_end = elem_base + run_elems;
                while uid_idx < sorted_indices.len() && (sorted_indices[uid_idx] as usize) < run_end
                {
                    let idx = sorted_indices[uid_idx] as usize;
                    let start = running_offset + (idx - elem_base) * step;
                    out_spans.push((narrow(start), group.value_min));
                    uid_idx += 1;
                }
                if uid_idx == sorted_indices.len() {
                    let &(last_start, last_len) = out_spans
                        .last()
                        .expect("non-empty sorted_indices pushes at least one span");
                    return Ok(last_start + last_len);
                }
                running_offset += run_elems * step;
                elem_base = run_end;
                remaining -= run_elems;
            } else {
                unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
                let group_end = elem_base + group_len;
                if (sorted_indices[uid_idx] as usize) >= group_end {
                    running_offset += group_buffer[..group_len]
                        .iter()
                        .map(|&v| v as usize)
                        .sum::<usize>();
                } else {
                    for (j, &len) in group_buffer[..group_len].iter().enumerate() {
                        if elem_base + j == sorted_indices[uid_idx] as usize {
                            let start: u32 = narrow(running_offset);
                            out_spans.push((start, len));
                            uid_idx += 1;
                            if uid_idx == sorted_indices.len() {
                                return Ok(start + len);
                            }
                        }
                        running_offset += len as usize;
                    }
                }
                elem_base = group_end;
                remaining -= group_len;
            }
        }
        Err(FrseError::CorruptBlock {
            detail: "requested anchor index exceeds packed length table",
        })
    }

    /// Read the first element in `O(1)` time with zero heap allocation (`None` if empty).
    pub(crate) fn first(&self) -> Result<Option<u32>, FrseError> {
        if self.count == 0 {
            return Ok(None);
        }
        let mut reader = WireReader::new(self.raw);
        let group_len = self.len().min(PACKED_GROUP_SIZE);
        let remaining_groups = self.len().div_ceil(PACKED_GROUP_SIZE);
        let group = parse_group(&mut reader, group_len, remaining_groups, PackedWidth::U32)?;
        if group.bit_width == 0 {
            return Ok(Some(group.value_min));
        }
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
        unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
        Ok(Some(group_buffer[0]))
    }

    /// Read the first and last elements in `O(1 + count / 64)` time with zero heap allocation
    /// (`None` if empty). Intermediate groups are skipped via their header without unpacking.
    pub(crate) fn first_and_last(&self) -> Result<Option<(u32, u32)>, FrseError> {
        if self.count == 0 {
            return Ok(None);
        }
        let mut reader = WireReader::new(self.raw);
        let mut remaining = self.len();
        let mut group_buffer = [0u32; PACKED_GROUP_SIZE];

        let first_group_len = remaining.min(PACKED_GROUP_SIZE);
        let first_remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
        let first_group = parse_group(
            &mut reader,
            first_group_len,
            first_remaining_groups,
            PackedWidth::U32,
        )?;
        let first_bit_width = first_group.bit_width;
        let first_value_min = first_group.value_min;
        let first_run_elems = remaining.min(first_group.run_groups * PACKED_GROUP_SIZE);
        let first = if first_bit_width == 0 {
            first_value_min
        } else {
            unpack_group_checked(
                first_group,
                first_group_len,
                PackedWidth::U32,
                &mut group_buffer,
            )?;
            group_buffer[0]
        };
        remaining -= first_run_elems;
        if remaining == 0 {
            reader.finish()?;
            let last = if first_bit_width == 0 {
                first_value_min
            } else {
                group_buffer[first_group_len - 1]
            };
            return Ok(Some((first, last)));
        }

        while remaining > PACKED_GROUP_SIZE {
            let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
            let group = parse_group(
                &mut reader,
                PACKED_GROUP_SIZE,
                remaining_groups,
                PackedWidth::U32,
            )?;
            let run_elems = remaining.min(group.run_groups * PACKED_GROUP_SIZE);
            remaining -= run_elems;
            if remaining == 0 {
                reader.finish()?;
                return Ok(Some((first, group.value_min)));
            }
        }
        let last_group = parse_group(&mut reader, remaining, 1, PackedWidth::U32)?;
        reader.finish()?;
        let last = if last_group.bit_width == 0 {
            last_group.value_min
        } else {
            unpack_group_checked(last_group, remaining, PackedWidth::U32, &mut group_buffer)?;
            group_buffer[remaining - 1]
        };
        Ok(Some((first, last)))
    }

    /// Build the `ceil(count / 64)` group byte-offset index for `O(1)` random access via
    /// [`Self::unpack_group_at`].
    pub(crate) fn group_offsets(&self) -> Result<Vec<u32>, FrseError> {
        let group_count = self.len().div_ceil(PACKED_GROUP_SIZE);
        // Cap initial reservation to `raw.len()` so malformed tiny payloads with huge `count`
        // fail in `parse_group` before allocating `O(count / 64)` memory.
        let mut group_byte_offsets = Vec::with_capacity(group_count.min(self.raw.len()));
        let mut reader = WireReader::new(self.raw);
        let mut remaining = self.len();
        while remaining > 0 {
            let offset = u32::try_from(reader.position()).map_err(|_| FrseError::CorruptBlock {
                detail: "packed integer group offset overflow",
            })?;
            let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
            let group_len = remaining.min(PACKED_GROUP_SIZE);
            // Validate and skip the group (or constant run); record `offset` for every covered
            // group so `unpack_group_at` can decode any group in the run directly.
            let group = parse_group(&mut reader, group_len, remaining_groups, PackedWidth::U32)?;
            for _ in 0..group.run_groups {
                group_byte_offsets.push(offset);
            }
            let run_elems = remaining.min(group.run_groups * PACKED_GROUP_SIZE);
            remaining -= run_elems;
        }
        reader.finish()?;
        Ok(group_byte_offsets)
    }

    /// Unpack the `group_index`-th 64-element group starting at `group_byte_start` (from
    /// [`Self::group_offsets`]) into `out` and return its valid length (`1..=PACKED_GROUP_SIZE`),
    /// validating canonical encoding.
    pub(crate) fn unpack_group_at(
        &self,
        group_index: usize,
        group_byte_start: u32,
        out: &mut [u32; PACKED_GROUP_SIZE],
    ) -> Result<usize, FrseError> {
        let group_start_element = group_index * PACKED_GROUP_SIZE;
        assert!(
            group_start_element < self.len(),
            "callers bounds-check group_index against the array group count"
        );
        let group_len = (self.len() - group_start_element).min(PACKED_GROUP_SIZE);
        let total_groups = self.len().div_ceil(PACKED_GROUP_SIZE);
        let mut reader = WireReader::new(&self.raw[group_byte_start as usize..]);
        let group = parse_group(&mut reader, group_len, total_groups, PackedWidth::U32)?;
        unpack_group_checked(group, group_len, PackedWidth::U32, out)?;
        Ok(group_len)
    }
}

/// Walk all `count` packed elements in `raw`, unpacking each `1..=64`-element group into a stack
/// buffer and passing it to `on_group` (short-circuiting on `Err`).
#[inline]
fn try_for_each_packed_group(
    raw: &[u8],
    count: usize,
    width: PackedWidth,
    mut on_group: impl FnMut(&[u32]) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let mut inner = WireReader::new(raw);
    let mut remaining = count;
    let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
    while remaining > 0 {
        let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
        let group_len = remaining.min(PACKED_GROUP_SIZE);
        let group = parse_group(&mut inner, group_len, remaining_groups, width)?;
        let run_groups = group.run_groups;
        if run_groups > 1 {
            group_buffer.fill(group.value_min);
            for _ in 0..run_groups {
                let len = remaining.min(PACKED_GROUP_SIZE);
                on_group(&group_buffer[..len])?;
                remaining -= len;
            }
        } else {
            unpack_group_checked(group, group_len, width, &mut group_buffer)?;
            on_group(&group_buffer[..group_len])?;
            remaining -= group_len;
        }
    }
    inner.finish()
}

/// Stream-read `count` `PackedU32` elements from `reader` group-by-group (`1..=64` values per
/// callback), returning the raw payload length before unpacking and short-circuiting on any
/// caller error so invalid constant runs fail in `O(1)` memory.
pub(crate) fn try_for_each_packed_u32_group(
    reader: &mut WireReader<'_>,
    count: usize,
    on_group: impl FnMut(&[u32]) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U32)?;
    try_for_each_packed_group(raw, count, PackedWidth::U32, on_group)
}

/// Read `count` `PackedU16` values, validating bounds, canonical group encoding, and `u16` range
/// before/during decoding.
pub(crate) fn read_packed_u16_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u16>, FrseError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U16)?;
    let initial_cap = count.min(raw.len().saturating_mul(PACKED_GROUP_SIZE));
    let mut values = Vec::with_capacity(initial_cap);
    try_for_each_packed_group(raw, count, PackedWidth::U16, |group| {
        for &value in group {
            values.push(narrow(value));
        }
        Ok(())
    })?;
    Ok(values)
}

/// Read `count` `PackedU32` values into `out` (replacing its contents), validating bounds and
/// canonical group encoding.
pub(crate) fn read_packed_u32_into(
    reader: &mut WireReader<'_>,
    count: usize,
    out: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U32)?;
    out.clear();
    let initial_cap = count.min(raw.len().saturating_mul(PACKED_GROUP_SIZE));
    out.reserve(initial_cap);
    try_for_each_packed_group(raw, count, PackedWidth::U32, |group| {
        out.extend_from_slice(group);
        Ok(())
    })
}

/// Read `count` `PackedU32` values, validating bounds and canonical group encoding.
#[cfg(test)]
pub(crate) fn read_packed_u32_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, FrseError> {
    let mut values = Vec::new();
    read_packed_u32_into(reader, count, &mut values)?;
    Ok(values)
}

/// Read `count` `PackedU32` element lengths and accumulate them directly into `count + 1`
/// prefix-sum offsets, enforcing canonical encoding and `u32` overflow bounds in one pass.
pub(crate) fn read_packed_u32_lens(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, FrseError> {
    let raw = borrow_packed_groups_raw(reader, count, PackedWidth::U32)?;
    let offset_count = count.checked_add(1).ok_or(FrseError::CorruptBlock {
        detail: "prefix-sum offset count overflow",
    })?;
    let initial_cap = offset_count.min(
        raw.len()
            .saturating_mul(PACKED_GROUP_SIZE)
            .saturating_add(1),
    );
    let mut prefix_offsets = Vec::with_capacity(initial_cap);
    prefix_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut inner = WireReader::new(raw);
    let mut remaining = count;
    let mut group_buffer = [0u32; PACKED_GROUP_SIZE];
    while remaining > 0 {
        let remaining_groups = remaining.div_ceil(PACKED_GROUP_SIZE);
        let group_len = remaining.min(PACKED_GROUP_SIZE);
        let group = parse_group(&mut inner, group_len, remaining_groups, PackedWidth::U32)?;
        if group.bit_width == 0 {
            let step = group.value_min;
            let run_elems = remaining.min(group.run_groups * PACKED_GROUP_SIZE);
            let end_offset = u64::from(running_offset) + u64::from(step) * (run_elems as u64);
            if u32::try_from(end_offset).is_err() {
                return Err(FrseError::CorruptBlock {
                    detail: "prefix-sum offset overflow",
                });
            }
            if step == 0 {
                prefix_offsets.resize(prefix_offsets.len() + run_elems, running_offset);
            } else {
                for _ in 0..run_elems {
                    running_offset += step;
                    prefix_offsets.push(running_offset);
                }
            }
            remaining -= run_elems;
        } else {
            unpack_group_checked(group, group_len, PackedWidth::U32, &mut group_buffer)?;
            let group_sum: u64 = group_buffer[..group_len]
                .iter()
                .map(|&len| u64::from(len))
                .sum();
            let end_offset = u64::from(running_offset) + group_sum;
            if u32::try_from(end_offset).is_err() {
                return Err(FrseError::CorruptBlock {
                    detail: "prefix-sum offset overflow",
                });
            }
            for slot in &mut group_buffer[..group_len] {
                running_offset += *slot;
                *slot = running_offset;
            }
            prefix_offsets.extend_from_slice(&group_buffer[..group_len]);
            remaining -= group_len;
        }
    }
    inner.finish()?;
    Ok(prefix_offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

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

            // Verify BorrowedPackedU32 sum(), unpack_into(), and unpack_group() match every element.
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
            let mut unpacked = vec![0u32; values.len()];
            borrowed.unpack_into(&mut unpacked).expect("unpack_into");
            assert_eq!(unpacked, values);
            let group_offsets = borrowed.group_offsets().expect("group_offsets");
            let mut group_buf = [0u32; PACKED_GROUP_SIZE];
            for (group_index, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
                let len = borrowed
                    .unpack_group_at(group_index, group_offsets[group_index], &mut group_buf)
                    .expect("unpack_group_at");
                assert_eq!(&group_buf[..len], chunk);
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
            let group_offsets = borrowed.group_offsets().expect("group_offsets");
            let mut group_buf = [0u32; PACKED_GROUP_SIZE];
            for (group_index, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
                let len = borrowed
                    .unpack_group_at(group_index, group_offsets[group_index], &mut group_buf)
                    .expect("unpack_group_at");
                assert_eq!(
                    &group_buf[..len],
                    chunk,
                    "unpack_group_at bit_width={bit_width} group={group_index}"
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
                                "range [{value_min}, {value_max}] count={count} \
                                 group [{low}, {high}]: estimate {estimate} < written {written}"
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
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&[33]), 1),
            Err(FrseError::CorruptBlock {
                detail: "packed integer bit_width out of range"
            })
        ));

        // 2. Non-canonical value_min_code = 1 with min = 0.
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&[0x40, 0]), 1),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer base width"
            })
        ));

        // 3. Non-canonical value_min_code = 2 with min = 5 (< 256).
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&[0x80, 5, 0]), 2),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer base width"
            })
        ));

        // 4. Non-canonical bit_width = 2 when delta_max = 1 (needs bit_width = 1).
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&[0x02, 0b0000_0100]), 2),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer group: width not minimal"
            })
        ));

        // 5. Non-canonical base: min = 0, deltas = [1, 2] (no delta is 0).
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&[0x02, 0b0000_1001]), 2),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer group: base is not the minimum"
            })
        ));

        // 6. Non-zero trailing padding bits for count = 2, bit_width = 1 (2 bits used, bit 2 set).
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&[0x01, 0b0000_0110]), 2),
            Err(FrseError::CorruptBlock {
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
            Err(FrseError::CorruptBlock {
                detail: "prefix-sum offset overflow"
            })
        ));

        // 8. OOM bomb: count = 2_000_000_000 with payload_len = 0 rejected before allocation.
        assert!(matches!(
            read_packed_u32_lens(&mut WireReader::new(&[0, 0, 0, 0]), 2_000_000_000),
            Err(FrseError::CorruptBlock {
                detail: "packed integer payload too short for group count"
            })
        ));

        // 9. OOM bomb: count = 2_000_000_000 with payload_len = 31_250_000 in 4B buffer ->
        //    Truncated.
        let big_len = 31_250_000u32.to_le_bytes();
        assert!(matches!(
            read_packed_u32_lens(&mut WireReader::new(&big_len), 2_000_000_000),
            Err(FrseError::Truncated { .. })
        ));

        // 10. PackedU16 rejects value_min_code = 3 (u32 base) and min + delta > u16::MAX.
        assert!(matches!(
            read_packed_u16_slice(&mut WireReader::new(&[0xC0, 0, 0, 1, 0]), 1),
            Err(FrseError::CorruptBlock {
                detail: "packed u16 base width out of range"
            })
        ));
        // `min = 65535` (`value_min_code = 2`), `bit_width = 1`, `deltas = [0, 1]`, so the second
        // value is 65536 > `u16::MAX`.
        assert!(matches!(
            read_packed_u16_slice(&mut WireReader::new(&[0x81, 0xFF, 0xFF, 0b10]), 2),
            Err(FrseError::CorruptBlock {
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
        // Group 3 (192..200): partial tail (8 elements), min=0, 1 big delta -> 2+1+4=7 <
        // 8*25b/8=25.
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

        // Zero-copy BorrowedPackedU32::unpack_into() and unpack_group() parity across every index.
        let mut borrow_reader = WireReader::new(&buffer);
        let borrowed = BorrowedPackedU32::borrow(
            &mut borrow_reader,
            u32::try_from(values.len()).expect("test sizes fit u32"),
        )
        .expect("sparse borrow");
        assert!(borrow_reader.finish().is_ok());
        let mut unpacked = vec![0u32; values.len()];
        borrowed
            .unpack_into(&mut unpacked)
            .expect("sparse unpack_into");
        assert_eq!(unpacked, values);
        let group_offsets = borrowed.group_offsets().expect("sparse group_offsets");
        let mut group_buf = [0u32; PACKED_GROUP_SIZE];
        for (group_index, chunk) in values.chunks(PACKED_GROUP_SIZE).enumerate() {
            let len = borrowed
                .unpack_group_at(group_index, group_offsets[group_index], &mut group_buf)
                .expect("sparse unpack_group_at");
            assert_eq!(
                &group_buf[..len],
                chunk,
                "borrowed mismatch at group {group_index}"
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
        assert!(matches!(
            read_packed_u32_slice(
                &mut WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 0, 8]),
                64
            ),
            Err(FrseError::CorruptBlock { .. })
        ));
        // 2. Non-ascending lane indices ([5, 5]) rejected.
        assert!(matches!(
            read_packed_u32_slice(
                &mut WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 2, 8, 5, 5, 200, 100]),
                64
            ),
            Err(FrseError::CorruptBlock { .. })
        ));
        // 3. Out-of-bounds lane index (64 >= 64) rejected.
        assert!(matches!(
            read_packed_u32_slice(
                &mut WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 1, 8, 64, 200]),
                64
            ),
            Err(FrseError::CorruptBlock { .. })
        ));
        // 4. Zero delta inside sparse payload rejected.
        assert!(matches!(
            read_packed_u32_slice(
                &mut WireReader::new(&[SPARSE_GROUP_BIT_WIDTH_TAG, 2, 8, 1, 2, 0, 200]),
                64
            ),
            Err(FrseError::CorruptBlock { .. })
        ));
        // 5. Sparse payload not strictly smaller than dense (bit_width=1, k=8: 2+8+1=11 >= 8)
        //    rejected.
        let mut reader = WireReader::new(&[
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
            read_packed_u32_slice(&mut reader, 64),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn write_packed_matches_counting_sink() {
        let mut mixed_u32 = vec![0u32; 200];
        // Group 0: sparse (min=0)
        mixed_u32[5] = 4000;
        mixed_u32[41] = 2048;
        // Group 1: dense (diverse values)
        for (offset, slot) in (0u32..).zip(&mut mixed_u32[64..128]) {
            *slot = 100 + offset * 37;
        }
        // Group 2: constant
        mixed_u32[128..192].fill(77_777);
        // Group 3: partial dense tail
        for (offset, slot) in (0u32..).zip(&mut mixed_u32[192..200]) {
            *slot = 10 + offset * 3;
        }

        let u32_cases: &[&[u32]] = &[
            &[],
            &[42],
            &[10; 64],
            &mixed_u32[..64],
            &mixed_u32[64..128],
            &mixed_u32,
        ];
        for &values in u32_cases {
            let mut vec_out = Vec::new();
            write_packed_u32_slice(values, &mut vec_out);

            let mut counter = CountingSink::default();
            write_packed_u32_slice(values, &mut counter);
            assert_eq!(counter.written_bytes(), vec_out.len() as u64);

            let mut reader = WireReader::new(&vec_out);
            let decoded = read_packed_u32_slice(&mut reader, values.len()).expect("roundtrip u32");
            assert_eq!(decoded, values);
            assert!(reader.finish().is_ok());
        }

        let u16_values: Vec<u16> = (0..135u16).map(|i| (i * 19) % 500).collect();
        let mut u16_vec = Vec::new();
        write_packed_u16_slice(&u16_values, &mut u16_vec);
        let mut u16_counter = CountingSink::default();
        write_packed_u16_slice(&u16_values, &mut u16_counter);
        assert_eq!(u16_counter.written_bytes(), u16_vec.len() as u64);
    }

    #[test]
    fn packed_u32_constant_run_rle_roundtrip_and_rejection() {
        // 1. 65,536 all-zero elements collapse to 4 (payload_len) + 3 (const run) = 7 bytes!
        let zeros = vec![0u32; 65_536];
        let mut wire = Vec::new();
        write_packed_u32_slice(&zeros, &mut wire);
        assert_eq!(wire.len(), 7);
        let mut counter = CountingSink::default();
        write_packed_u32_slice(&zeros, &mut counter);
        assert_eq!(counter.written_bytes(), 7);
        let borrowed =
            BorrowedPackedU32::borrow(&mut WireReader::new(&wire), 65_536).expect("borrow");
        assert_eq!(borrowed.sum().expect("sum"), 0);
        assert_eq!(borrowed.first().expect("first"), Some(0));
        assert_eq!(
            borrowed.first_and_last().expect("first_and_last"),
            Some((0, 0))
        );
        let offsets = read_packed_u32_lens(&mut WireReader::new(&wire), 65_536).expect("lens");
        assert_eq!(offsets.len(), 65_537);
        assert_eq!(offsets[65_536], 0);

        // 2. Mixed: 10 zero groups, 1 dense group, 5 constant(42) groups, 1 sparse group,
        //    3 constant(100_000) groups + partial tail of 17 elements of 100_000.
        let mut mixed = Vec::new();
        mixed.extend(std::iter::repeat_n(0u32, 64 * 10));
        mixed.extend(1u32..=64);
        mixed.extend(std::iter::repeat_n(42u32, 64 * 5));
        let mut sparse_grp = vec![10u32; 64];
        sparse_grp[7] = 5000;
        mixed.extend(&sparse_grp);
        mixed.extend(std::iter::repeat_n(100_000u32, 64 * 3 + 17));

        let mut mwire = Vec::new();
        write_packed_u32_slice(&mixed, &mut mwire);
        let mut mcounter = CountingSink::default();
        write_packed_u32_slice(&mixed, &mut mcounter);
        assert_eq!(mcounter.written_bytes(), mwire.len() as u64);

        let dec =
            read_packed_u32_slice(&mut WireReader::new(&mwire), mixed.len()).expect("roundtrip");
        assert_eq!(dec, mixed);
        let mb = BorrowedPackedU32::borrow(&mut WireReader::new(&mwire), narrow(mixed.len()))
            .expect("borrow");
        assert_eq!(mb.sum().expect("sum"), mixed.iter().sum::<u32>());
        assert_eq!(
            mb.first_and_last().expect("first_and_last"),
            Some((0, 100_000))
        );
        let goffs = mb.group_offsets().expect("group_offsets");
        let mut gbuf = [0u32; PACKED_GROUP_SIZE];
        for (gi, &off) in goffs.iter().enumerate() {
            let glen = mb
                .unpack_group_at(gi, off, &mut gbuf)
                .expect("unpack_group_at");
            assert_eq!(&gbuf[..glen], &mixed[gi * 64..gi * 64 + glen]);
        }

        // 3. Rejection of malformed constant runs:
        // Non-canonical run of 2 zeros (2 B == 2 separate 1-B groups).
        let non_canon_zeros = [2u8, 0, 0, 0, CONSTANT_RUN_BIT_WIDTH_TAG, 0];
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&non_canon_zeros), 128),
            Err(FrseError::CorruptBlock { .. })
        ));
        // Run exceeds remaining groups (run of 5 groups for 3-group array).
        let over_run = [2u8, 0, 0, 0, CONSTANT_RUN_BIT_WIDTH_TAG, 3];
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&over_run), 192),
            Err(FrseError::CorruptBlock { .. })
        ));
        // Overlong varint in run length ([0x80, 0x00]).
        let overlong_varint = [3u8, 0, 0, 0, CONSTANT_RUN_BIT_WIDTH_TAG, 0x80, 0x00];
        assert!(matches!(
            read_packed_u32_slice(&mut WireReader::new(&overlong_varint), 640),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn unpack_deltas_all_bit_widths_and_partial_group_lengths() {
        const LENGTHS: [usize; 13] = [1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 32, 63, 64];
        let mut reused = Vec::new();
        for bit_width in 1u32..=32 {
            let delta_max = if bit_width == 32 {
                u32::MAX
            } else {
                (1u32 << bit_width) - 1
            };
            let base = if bit_width == 32 { 0 } else { 5 };
            for &len in &LENGTHS {
                if len == 1 {
                    continue;
                }
                let values: Vec<u32> = (0..len)
                    .map(|i| match i {
                        0 => base,
                        1 => base + delta_max,
                        _ => base + (narrow::<u32, _>(i).wrapping_mul(2_654_435_761) & delta_max),
                    })
                    .collect();
                let mut wire = Vec::new();
                write_packed_u32_slice(&values, &mut wire);
                let mut reader = WireReader::new(&wire);
                read_packed_u32_into(&mut reader, values.len(), &mut reused)
                    .expect("read_packed_u32_into");
                assert_eq!(reused, values, "bw={bit_width} len={len}");
                assert!(reader.finish().is_ok());
            }
        }
    }

    #[test]
    fn packed_readers_reject_forged_huge_count_on_tiny_payload_without_oom() {
        // 5-byte malformed payload (`payload_len = 1`, `raw = [0xFF]`) claiming 2B elements.
        let forged = [1u8, 0, 0, 0, 0xFF];
        let huge_count = 2_000_000_000usize;
        assert!(read_packed_u16_slice(&mut WireReader::new(&forged), huge_count).is_err());
        assert!(read_packed_u32_slice(&mut WireReader::new(&forged), huge_count).is_err());
        assert!(read_packed_u32_lens(&mut WireReader::new(&forged), huge_count).is_err());
        let borrowed = BorrowedPackedU32::borrow(&mut WireReader::new(&forged), narrow(huge_count))
            .expect("borrow");
        assert!(borrowed.group_offsets().is_err());
    }
}
