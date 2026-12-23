//! Checked wire-format reader, single-source-of-truth writer sink, and 64-element FOR mini-block
//! packed integer primitive (`PackedU32`).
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
use crate::util::{low_u32, narrow, u64_to_usize};

/// Number of integers per packed FOR mini-block group (`64`, matching `MINI_BLOCK_ROWS` and
/// `BITMAP_WORD_BITS`).
pub(crate) const PACKED_GROUP_SIZE: usize = 64;

/// Special `bit_width` tag (`63`, out of range of dense `0..=32`) indicating a Sparse FOR
/// mini-block.
const SPARSE_GROUP_BIT_WIDTH_TAG: u8 = 63;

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
    fn write_varint_u32(&mut self, mut value: u32) {
        while value >= 0x80 {
            self.push_byte(narrow::<u8, _>((value & 0x7F) | 0x80));
            value >>= 7;
        }
        self.push_byte(narrow(value));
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
    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len() - self.position()
    }

    /// Verify that at least `len` bytes remain without advancing the cursor.
    #[inline]
    fn ensure_remaining(&self, len: usize) -> Result<(), FrseError> {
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
    pub(crate) fn read_rest(&mut self) -> &'a [u8] {
        let start = self.position();
        self.offset = self.bytes.len() as u64;
        &self.bytes[start..]
    }

    /// Read a canonical LEB128 `u32` varint (rejecting overflow and overlong encodings).
    #[inline]
    pub(crate) fn read_varint_u32(&mut self) -> Result<u32, FrseError> {
        let mut val = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            if shift == 28 && (b & 0xF0) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "varint overflows u32",
                });
            }
            val |= u32::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                if shift > 0 && b == 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "non-canonical overlong varint",
                    });
                }
                return Ok(val);
            }
            shift += 7;
        }
        Err(FrseError::CorruptBlock {
            detail: "varint exceeds 5 bytes",
        })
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
// 64-ELEMENT FOR MINI-BLOCK INTEGER WIRE PRIMITIVE (`PackedU32`)
// ================================================================================================
//
// Wire layout for `count` unsigned 32-bit integers:
// - `count == 0`: 0 bytes.
// - `1 <= count <= 64`: 1 mini-block group directly on the wire.
// - `count > 64`: `payload_len: u32 LE`, followed by `ceil(count / 64)` consecutive groups
//   occupying exactly `payload_len` bytes. Because every group is at least 1 byte,
//   `payload_len >= ceil(count / 64)` guarantees `count <= 64 * payload_len` before allocation.
//
// Each group of `group_len` (`1..=64`) values:
// - `header: u8`: `(value_min_code << 6) | bit_width`, where:
//   - `bit_width = header & 0x3F`: bit width of `(value - min)` in `0..=32`.
//   - `value_min_code = header >> 6`: minimal LE byte width of `min`:
//     `0` -> `min == 0` (0B), `1` -> `u8` (`1..=255`), `2` -> `u16` (`256..=65535`),
//     `3` -> `u32` (`>= 65536`).
// - `min`: `0`, `1`, `2`, or `4` bytes (LE).
// - `packed`: `ceil(group_len * bit_width / 8)` bytes, LSB-first bit-packed `(value - min)` deltas.
//
// Canonical invariants enforced on decode:
// 1. `min` uses the minimal `value_min_code`.
// 2. When `bit_width > 0`: at least one element has `delta == 0` (`min` is the true group minimum)
//    and `delta_max >= (1 << (bit_width - 1))` (`bit_width` is the exact minimal bit width).
// 3. Unused high bits in the final byte of `packed` (when `(group_len * bit_width) % 8 != 0`) are
//    `0`.
// 4. `min + delta_max` does not overflow `u32::MAX`.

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
pub(crate) const fn packed_group_wire_len(group_len: usize, values: RangeInclusive<u32>) -> usize {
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

/// Values a packed array stores, handed to the writers and estimators one group at a time as
/// `u32`s, so the `[u32]` and length-of-offsets forms share one code path.
pub(crate) trait PackedValues {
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

/// Element lengths (`offsets[i + 1] - offsets[i]`) of a prefix-sum offsets array.
pub(crate) struct PackedLens<'a> {
    prefix_offsets: &'a [u32],
}

impl<'a> PackedLens<'a> {
    pub(crate) fn new(prefix_offsets: &'a [u32]) -> Self {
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
        let offs = &self.prefix_offsets[range.start..=range.end];
        let mut non_monotonic = false;
        for (target, pair) in group.iter_mut().zip(offs.windows(2)) {
            non_monotonic |= pair[1] < pair[0];
            *target = pair[1].wrapping_sub(pair[0]);
        }
        assert!(!non_monotonic, "prefix-sum offsets must be monotonic");
        group
    }
}

/// Bit-pack `values` (`0..=64` values, each guaranteed to fit in `bit_width` bits by caller)
/// LSB-first into `out`.
pub(crate) fn pack_lsb_u32(values: &[u32], bit_width: u8, out: &mut impl WireSink) {
    let count = values.len();
    assert!(
        count <= PACKED_GROUP_SIZE,
        "pack_lsb_u32 handles at most PACKED_GROUP_SIZE values"
    );
    match bit_width {
        0 => {}
        8 => {
            let mut buffer = [0u8; PACKED_GROUP_SIZE];
            for (target, &val) in buffer[..count].iter_mut().zip(values.iter()) {
                *target = val.to_le_bytes()[0];
            }
            out.extend_bytes(&buffer[..count]);
        }
        16 => {
            let mut buffer = [0u8; PACKED_GROUP_SIZE * 2];
            for (dst, &val) in buffer[..count * 2]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(values.iter())
            {
                let le = val.to_le_bytes();
                dst[0] = le[0];
                dst[1] = le[1];
            }
            out.extend_bytes(&buffer[..count * 2]);
        }
        32 => {
            let mut buffer = [0u8; PACKED_GROUP_SIZE * 4];
            for (index, &val) in values.iter().enumerate() {
                buffer[index * 4..index * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
            out.extend_bytes(&buffer[..count * 4]);
        }
        _ => {
            let bit_width_u32 = u32::from(bit_width);
            let mut bit_buffer = 0u64;
            let mut bits_in_buffer = 0u32;
            let mut buffer = [0u8; PACKED_GROUP_SIZE * 4];
            let mut out_len = 0usize;
            for &val in values {
                bit_buffer |= u64::from(val) << bits_in_buffer;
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

/// Write a single constant (`bit_width == 0`) FOR mini-block group whose every element equals
/// `value` into `out` in `O(1)` time.
#[inline]
pub(super) fn write_constant_packed_group(value: u32, out: &mut impl WireSink) {
    let code = value_min_code_of(value);
    out.push_byte(code << 6);
    write_value_min(value, code, out);
}

#[inline]
fn write_sparse_group_deltas(
    dense_deltas: &[u32],
    exception_count: usize,
    bit_width: u8,
    out: &mut impl WireSink,
) {
    let mut exception_indices = [0u8; PACKED_GROUP_SIZE];
    let mut exception_deltas = [0u32; PACKED_GROUP_SIZE];
    let mut exc_pos = 0usize;
    for (lane, &delta) in dense_deltas.iter().enumerate() {
        if delta != 0 {
            exception_indices[exc_pos] = narrow(lane);
            exception_deltas[exc_pos] = delta;
            exc_pos += 1;
        }
    }
    assert_eq!(
        exc_pos, exception_count,
        "every non-zero delta is an exception"
    );
    out.push_byte(narrow(exception_count));
    out.push_byte(bit_width);
    out.extend_bytes(&exception_indices[..exception_count]);
    pack_lsb_u32(&exception_deltas[..exception_count], bit_width, out);
}

/// Write a single canonical FOR mini-block group (`1 <= count <= 64`) from `values` in two passes
/// (pass 1: `min`, `max`, `sum`; pass 2: `deltas`, `exception_count`, `or_acc`), returning the
/// group's exact `u64` element sum and automatically selecting Sparse FOR whenever it is strictly
/// smaller than Dense FOR.
pub(super) fn write_packed_group_and_sum(values: &[u32], out: &mut impl WireSink) -> u64 {
    let count = values.len();
    assert!(
        (1..=PACKED_GROUP_SIZE).contains(&count),
        "a packed group holds 1..=PACKED_GROUP_SIZE values"
    );
    let mut value_min = values[0];
    let mut value_max = values[0];
    let mut group_sum = u64::from(values[0]);
    for &value in &values[1..] {
        value_min = value_min.min(value);
        value_max = value_max.max(value);
        group_sum += u64::from(value);
    }
    if value_min == value_max {
        write_constant_packed_group(value_min, out);
        return group_sum;
    }

    let bit_width: u8 = narrow(delta_bit_width(value_max - value_min));
    let mut dense_deltas = [0u32; PACKED_GROUP_SIZE];
    let mut exception_count = 0usize;
    let mut or_acc = 0u32;
    for (target, &value) in dense_deltas[..count].iter_mut().zip(values.iter()) {
        // `value >= value_min` holds for every element by Pass 1.
        let delta = value.wrapping_sub(value_min);
        *target = delta;
        exception_count += usize::from(delta != 0);
        or_acc |= delta;
    }
    let width_mask = if bit_width == 32 {
        u32::MAX
    } else {
        (1u32 << u32::from(bit_width)) - 1
    };
    assert!(
        or_acc <= width_mask,
        "packed deltas must fit within derived bit_width"
    );

    let value_min_code = value_min_code_of(value_min);
    let use_sparse = sparse_is_canonical(count, exception_count, u32::from(bit_width));
    let header = (value_min_code << 6)
        | if use_sparse {
            SPARSE_GROUP_BIT_WIDTH_TAG
        } else {
            bit_width
        };
    let start = out.written_bytes();
    out.push_byte(header);
    write_value_min(value_min, value_min_code, out);
    if use_sparse {
        write_sparse_group_deltas(&dense_deltas[..count], exception_count, bit_width, out);
    } else {
        pack_lsb_u32(&dense_deltas[..count], bit_width, out);
    }
    let expected_payload = if use_sparse {
        sparse_group_payload_bytes(exception_count, usize::from(bit_width))
    } else {
        (count * usize::from(bit_width)).div_ceil(8)
    };
    debug_assert_eq!(
        out.written_bytes() - start,
        (1 + value_min_code_bytes(value_min_code) + expected_payload) as u64,
        "the written group matches the expected wire size"
    );
    group_sum
}

/// Write a single canonical FOR mini-block group (`1 <= count <= 64`) from `values`,
/// automatically selecting Sparse FOR whenever it is strictly smaller than Dense FOR.
pub(crate) fn write_packed_group(values: &[u32], out: &mut impl WireSink) {
    let _ = write_packed_group_and_sum(values, out);
}

/// Parsed single FOR mini-block group header and borrowed delta slice.
pub(super) struct ParsedGroup<'a> {
    pub(super) value_min: u32,
    pub(super) bit_width: u8,
    /// `None` for dense FOR (`packed` has `group_len` deltas); `Some(indices)` for sparse FOR
    /// (`indices.len() == k` strictly ascending lane indices, `packed` has `k` non-zero deltas).
    pub(super) sparse_indices: Option<&'a [u8]>,
    pub(super) packed: &'a [u8],
}

/// Widest dense delta bit width a `PackedU32` group may declare.
const PACKED_U32_BIT_WIDTH_MAX: u8 = 32;

/// Read canonical group minimum `value_min` for a 2-bit `value_min_code`.
#[inline]
fn read_canonical_value_min(
    reader: &mut WireReader<'_>,
    value_min_code: u8,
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

/// Parse a single FOR mini-block group header (dense or sparse) from `reader` and validate
/// structural bounds, canonical `value_min_code`, `bit_width <= 32`, and canonical sparse-vs-dense
/// choice.
#[inline]
pub(super) fn parse_group<'a>(
    reader: &mut WireReader<'a>,
    group_len: usize,
) -> Result<ParsedGroup<'a>, FrseError> {
    let header = reader.read_u8()?;
    let bit_width_field = header & 0x3F;
    let value_min_code = header >> 6;
    if bit_width_field == SPARSE_GROUP_BIT_WIDTH_TAG {
        let value_min = read_canonical_value_min(reader, value_min_code)?;
        let exception_count = usize::from(reader.read_u8()?);
        let bit_width = reader.read_u8()?;
        if bit_width > PACKED_U32_BIT_WIDTH_MAX {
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
            sparse_indices: Some(sparse_indices),
            packed,
        });
    }
    if bit_width_field > PACKED_U32_BIT_WIDTH_MAX {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer bit_width out of range",
        });
    }
    let value_min = read_canonical_value_min(reader, value_min_code)?;
    let packed_bytes = (group_len * usize::from(bit_width_field)).div_ceil(8);
    let packed = reader.read_bytes(packed_bytes)?;
    Ok(ParsedGroup {
        value_min,
        bit_width: bit_width_field,
        sparse_indices: None,
        packed,
    })
}

/// Unpack `count` (`0..=64`) LSB-first `bit_width`-bit unsigned integers from `packed`
/// (which must hold at least `ceil(count * bit_width / 8)` bytes) into `out[..count]`.
#[inline(never)]
pub(crate) fn unpack_lsb_u32(
    packed: &[u8],
    count: usize,
    bit_width: u8,
    out: &mut [u32; PACKED_GROUP_SIZE],
) {
    assert!(
        count <= PACKED_GROUP_SIZE,
        "packed group count fits in PACKED_GROUP_SIZE"
    );
    if count == 0 {
        return;
    }
    match bit_width {
        0 => out[..count].fill(0),
        1 => unpack_deltas_subbyte::<1, 8>(packed, &mut out[..count]),
        2 => unpack_deltas_subbyte::<2, 4>(packed, &mut out[..count]),
        3 => unpack_deltas_octet::<3>(packed, count, out),
        4 => unpack_deltas_subbyte::<4, 2>(packed, &mut out[..count]),
        5 => unpack_deltas_octet::<5>(packed, count, out),
        6 => unpack_deltas_octet::<6>(packed, count, out),
        7 => unpack_deltas_octet::<7>(packed, count, out),
        8 => {
            for (target, &byte) in out[..count].iter_mut().zip(packed.iter()) {
                *target = u32::from(byte);
            }
        }
        9 => unpack_deltas_9_to_12::<9>(packed, count, out),
        10 => unpack_deltas_9_to_12::<10>(packed, count, out),
        11 => unpack_deltas_9_to_12::<11>(packed, count, out),
        12 => unpack_deltas_9_to_12::<12>(packed, count, out),
        16 => {
            for (target, chunk) in out[..count]
                .iter_mut()
                .zip(packed.as_chunks::<2>().0.iter())
            {
                *target = u32::from(u16::from_le_bytes(*chunk));
            }
        }
        32 => {
            for (target, chunk) in out[..count]
                .iter_mut()
                .zip(packed.as_chunks::<4>().0.iter())
            {
                *target = u32::from_le_bytes(*chunk);
            }
        }
        _ => unpack_deltas_bit_packed(packed, count, bit_width, out),
    }
}

/// Unpack `count` (`1..=64`) LSB-first `bit_width`-bit deltas (`bit_width > 0`) into
/// `deltas[..count]`. When `VALIDATE` is `true`, verifies zero trailing padding bits and returns
/// `(non_zero_count, delta_max)`; when `VALIDATE` is `false` (already-validated views), skips the
/// extra 64-element scan and returns `(0, 0)`.
fn unpack_deltas_checked<const VALIDATE: bool>(
    packed: &[u8],
    count: usize,
    bit_width: u8,
    deltas: &mut [u32; PACKED_GROUP_SIZE],
) -> Result<(usize, u32), FrseError> {
    assert!(
        count <= PACKED_GROUP_SIZE,
        "packed group count fits in PACKED_GROUP_SIZE"
    );
    let total_bits = count * usize::from(bit_width);
    assert_eq!(
        packed.len(),
        total_bits.div_ceil(8),
        "parse_group borrows exactly ceil(count * bit_width / 8) packed bytes"
    );
    if VALIDATE {
        let tail_bits: u32 = narrow(total_bits & BYTE_BIT_MASK);
        // `tail_bits != 0` means `total_bits > 0`, so the short-circuit guards the last-byte index.
        if tail_bits != 0 && packed[packed.len() - 1] >> tail_bits != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "packed integer group has non-zero padding bits",
            });
        }
    }
    unpack_lsb_u32(packed, count, bit_width, deltas);
    if !VALIDATE {
        return Ok((0, 0));
    }
    let mut non_zero_count = 0usize;
    let mut delta_max = 0u32;
    for &delta in &deltas[..count] {
        non_zero_count += usize::from(delta != 0);
        delta_max = delta_max.max(delta);
    }
    Ok((non_zero_count, delta_max))
}

#[inline]
fn unpack_deltas_subbyte<const W: usize, const PER_BYTE: usize>(packed: &[u8], out: &mut [u32]) {
    const {
        assert!(W * PER_BYTE == 8, "subbyte widths divide 8 evenly");
    }
    let mask = (1u8 << W) - 1;
    let (chunks, tail) = out.as_chunks_mut::<PER_BYTE>();
    for (chunk, &byte) in chunks.iter_mut().zip(packed.iter()) {
        for (i, slot) in chunk.iter_mut().enumerate() {
            *slot = u32::from((byte >> (i * W)) & mask);
        }
    }
    if !tail.is_empty() {
        let mut byte = packed[chunks.len()];
        for slot in tail {
            *slot = u32::from(byte & mask);
            byte >>= W;
        }
    }
}

/// Unpack `count` (`<= 64`) `W`-bit deltas (`W` in `{3, 5, 6, 7}`) eight lanes per 64-bit load
/// into a fixed `[u32; 64]` stack array with zero dynamic slice bounds checks.
#[inline]
fn unpack_deltas_octet<const W: usize>(
    packed: &[u8],
    count: usize,
    out: &mut [u32; PACKED_GROUP_SIZE],
) {
    const {
        assert!(W >= 1 && W <= 7, "octet unpack handles 1..=7 bit widths");
        assert!(7 * W + 8 <= PACKED_GROUP_SIZE);
    }
    let mask = (1u64 << W) - 1;
    let octets = count.div_ceil(8);
    let mut padded = [0u8; PACKED_GROUP_SIZE];
    let src: &[u8] = if packed.len() >= (octets - 1) * W + 8 {
        packed
    } else {
        let need = (count * W).div_ceil(8);
        padded[..need].copy_from_slice(&packed[..need]);
        &padded
    };
    let (chunks, _) = out.as_chunks_mut::<8>();
    for (octet_idx, chunk) in chunks[..octets].iter_mut().enumerate() {
        let byte_offset = octet_idx * W;
        let word = u64::from_le_bytes(
            *src[byte_offset..]
                .first_chunk::<8>()
                .expect("octet_idx < 8 and W <= 7 keeps every octet + 8 bytes within src"),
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
}

/// Unpack `count` (`<= 64`) `W`-bit deltas (`W` in `{9, 10, 11, 12}`) with compile-time shifts
/// and zero runtime division (4 lanes per `u64` load).
#[inline]
fn unpack_deltas_9_to_12<const W: usize>(
    packed: &[u8],
    count: usize,
    out: &mut [u32; PACKED_GROUP_SIZE],
) {
    let need = (count * W).div_ceil(8);
    let mut padded = [0u8; PACKED_GROUP_SIZE * 2];
    let src: &[u8] = if packed.len() >= need + 8 {
        packed
    } else {
        padded[..need].copy_from_slice(&packed[..need]);
        &padded
    };
    let read64 = |off: usize| -> u64 {
        u64::from_le_bytes(
            *src[off..]
                .first_chunk::<8>()
                .expect("src carries >= 8 readable bytes past every 9..=12-bit chunk"),
        )
    };
    let mask = (1u32 << W) - 1;
    let target = &mut out[..count];
    if W == 10 || W == 12 {
        let stride = (4 * W) / 8;
        let (chunks, tail) = target.as_chunks_mut::<4>();
        for (idx, chunk) in chunks.iter_mut().enumerate() {
            let w = read64(idx * stride);
            chunk[0] = low_u32(w) & mask;
            chunk[1] = low_u32(w >> W) & mask;
            chunk[2] = low_u32(w >> (W * 2)) & mask;
            chunk[3] = low_u32(w >> (W * 3)) & mask;
        }
        if !tail.is_empty() {
            let mut w = read64(chunks.len() * stride);
            for slot in tail {
                *slot = low_u32(w) & mask;
                w >>= W;
            }
        }
    } else {
        let half_byte = (4 * W) / 8;
        let (chunks, tail) = target.as_chunks_mut::<8>();
        for (idx, chunk) in chunks.iter_mut().enumerate() {
            let base = idx * W;
            let w0 = read64(base);
            chunk[0] = low_u32(w0) & mask;
            chunk[1] = low_u32(w0 >> W) & mask;
            chunk[2] = low_u32(w0 >> (W * 2)) & mask;
            chunk[3] = low_u32(w0 >> (W * 3)) & mask;
            let w1 = read64(base + half_byte) >> 4;
            chunk[4] = low_u32(w1) & mask;
            chunk[5] = low_u32(w1 >> W) & mask;
            chunk[6] = low_u32(w1 >> (W * 2)) & mask;
            chunk[7] = low_u32(w1 >> (W * 3)) & mask;
        }
        if !tail.is_empty() {
            let mut bit_off = chunks.len() * W * 8;
            for slot in tail {
                *slot = low_u32(read64(bit_off >> 3) >> (bit_off & BYTE_BIT_MASK)) & mask;
                bit_off += W;
            }
        }
    }
}

#[inline(always)]
fn unpack_padded_lanes<const LANES: usize>(
    packed: &[u8],
    bit_width: usize,
    mask: u32,
    out: &mut [u32],
) {
    let (chunks, tail) = out.as_chunks_mut::<LANES>();
    let mut bit_pos = 0usize;
    for chunk in chunks {
        let word = u64::from_le_bytes(
            *packed[bit_pos >> 3..]
                .first_chunk::<8>()
                .expect("padded packed slice carries >= 8 bytes past every lane"),
        ) >> (bit_pos & BYTE_BIT_MASK);
        let mut w = word;
        for slot in chunk {
            *slot = low_u32(w) & mask;
            w >>= bit_width;
        }
        bit_pos += bit_width * LANES;
    }
    if !tail.is_empty() {
        let mut w = u64::from_le_bytes(
            *packed[bit_pos >> 3..]
                .first_chunk::<8>()
                .expect("padded packed slice carries >= 8 bytes past tail"),
        ) >> (bit_pos & BYTE_BIT_MASK);
        for slot in tail {
            *slot = low_u32(w) & mask;
            w >>= bit_width;
        }
    }
}

/// Unpack `count` (`<= 64`) LSB-first `bit_width`-bit deltas (`bit_width` in `13..=31`).
/// Takes a zero-division multi-lane fast path when `packed` carries `+8B` trailing padding.
#[inline]
fn unpack_deltas_bit_packed(
    packed: &[u8],
    count: usize,
    bit_width: u8,
    deltas: &mut [u32; PACKED_GROUP_SIZE],
) {
    let bit_width_usize = usize::from(bit_width);
    let mask = (1u64 << u32::from(bit_width)) - 1;
    let mask_u32 = low_u32(mask);
    if packed.len() >= (count * bit_width_usize).div_ceil(8) + 8 {
        let target = &mut deltas[..count];
        match bit_width {
            13..=16 => unpack_padded_lanes::<3>(packed, bit_width_usize, mask_u32, target),
            17..=28 => unpack_padded_lanes::<2>(packed, bit_width_usize, mask_u32, target),
            _ => unpack_padded_lanes::<1>(packed, bit_width_usize, mask_u32, target),
        }
        return;
    }
    // Exact bulk lane limit: lane `i` has `(i * W) >> 3 + 8 <= packed.len()` iff
    // `i * W < (packed.len() - 7) * 8`, i.e., `i < ceil((packed.len() - 7) * 8 / W)`.
    let bulk_count = if packed.len() >= 8 {
        ((packed.len() - 7) * 8)
            .div_ceil(bit_width_usize)
            .min(count)
    } else {
        0
    };
    let mut bit_pos = 0usize;
    for target in &mut deltas[..bulk_count] {
        let byte_index = bit_pos >> 3;
        let word = u64::from_le_bytes(
            *packed[byte_index..]
                .first_chunk::<8>()
                .expect("bulk_count guarantees byte_index + 8 <= packed.len()"),
        );
        *target = low_u32((word >> (bit_pos & BYTE_BIT_MASK)) & mask);
        bit_pos += bit_width_usize;
    }
    if bulk_count < count {
        let tail_start = packed.len().saturating_sub(8);
        let mut tail_bytes = [0u8; 8];
        let tail_slice = &packed[tail_start..];
        tail_bytes[..tail_slice.len()].copy_from_slice(tail_slice);
        let tail_word = u64::from_le_bytes(tail_bytes);
        let tail_bit_base = tail_start << 3;
        for target in &mut deltas[bulk_count..count] {
            let rel_shift = bit_pos - tail_bit_base;
            *target = low_u32((tail_word >> rel_shift) & mask);
            bit_pos += bit_width_usize;
        }
    }
}

/// Check a packed group's widest delta `delta_max`: it must use the top bit of `bit_width`
/// (minimal width; `width_detail` names the group kind in the error), and `value_min + delta_max`
/// must not overflow `u32`.
fn check_group_delta_max(
    value_min: u32,
    bit_width: u8,
    delta_max: u32,
    width_detail: &'static str,
) -> Result<(), FrseError> {
    if (delta_max >> (u32::from(bit_width) - 1)) == 0 {
        return Err(FrseError::CorruptBlock {
            detail: width_detail,
        });
    }
    if value_min.checked_add(delta_max).is_none() {
        return Err(FrseError::CorruptBlock {
            detail: "packed integer value overflow",
        });
    }
    Ok(())
}

fn unpack_sparse_group_checked<const VALIDATE: bool>(
    group: ParsedGroup<'_>,
    indices: &[u8],
    group_len: usize,
    out: &mut [u32; PACKED_GROUP_SIZE],
) -> Result<(), FrseError> {
    let ParsedGroup {
        value_min,
        bit_width,
        packed,
        ..
    } = group;
    let exception_count = indices.len();
    let mut exception_deltas = [0u32; PACKED_GROUP_SIZE];
    let (non_zero_count, delta_max) = unpack_deltas_checked::<VALIDATE>(
        packed,
        exception_count,
        bit_width,
        &mut exception_deltas,
    )?;
    if VALIDATE {
        // Canonical exceptions differ from the base value, and their widest delta uses the top bit.
        if non_zero_count != exception_count {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical sparse packed integer group: zero exception delta",
            });
        }
        check_group_delta_max(
            value_min,
            bit_width,
            delta_max,
            "non-canonical sparse packed integer group: width not minimal",
        )?;
    }
    out[..group_len].fill(value_min);
    let mut previous_index: Option<usize> = None;
    for (position, &raw_index) in indices.iter().enumerate() {
        let lane = usize::from(raw_index);
        if VALIDATE {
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
        }
        out[lane] = value_min + exception_deltas[position];
    }
    Ok(())
}

/// Unpack one FOR mini-block group (`1 <= group_len <= 64`) into `out[..group_len]`, enforcing
/// full canonical validation when `VALIDATE` is `true` and skipping redundant validation scans on
/// already-validated views when `VALIDATE` is `false`.
#[inline]
pub(super) fn unpack_group_checked<const VALIDATE: bool>(
    group: ParsedGroup<'_>,
    group_len: usize,
    out: &mut [u32; PACKED_GROUP_SIZE],
) -> Result<(), FrseError> {
    if group.bit_width == 0 {
        out[..group_len].fill(group.value_min);
        return Ok(());
    }
    if let Some(indices) = group.sparse_indices {
        return unpack_sparse_group_checked::<VALIDATE>(group, indices, group_len, out);
    }
    let ParsedGroup {
        value_min,
        bit_width,
        packed,
        ..
    } = group;

    let (non_zero_count, delta_max) =
        unpack_deltas_checked::<VALIDATE>(packed, group_len, bit_width, out)?;
    if VALIDATE {
        // A canonical group's base is its minimum (some delta is zero), and its widest delta uses
        // the top bit.
        if non_zero_count == group_len {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer group: base is not the minimum",
            });
        }
        check_group_delta_max(
            value_min,
            bit_width,
            delta_max,
            "non-canonical packed integer group: width not minimal",
        )?;
        if sparse_is_canonical(group_len, non_zero_count, u32::from(bit_width)) {
            return Err(FrseError::CorruptBlock {
                detail: "non-canonical dense packed integer group should use sparse encoding",
            });
        }
    }
    if value_min != 0 {
        for slot in &mut out[..group_len] {
            *slot += value_min;
        }
    }
    Ok(())
}

/// Read a single `bit_width`-bit (`1..=32`) LSB-first unsigned value at `index` from `packed`.
#[inline]
pub(crate) fn read_lsb_u32(packed: &[u8], bit_width: u8, index: usize) -> u32 {
    let bit_pos = index * usize::from(bit_width);
    let byte_off = bit_pos >> 3;
    let shift = bit_pos & BYTE_BIT_MASK;
    let word = if let Some(chunk) = packed.get(byte_off..).and_then(|s| s.first_chunk::<8>()) {
        u64::from_le_bytes(*chunk)
    } else {
        let mut buf = [0u8; 8];
        let tail = &packed[byte_off..];
        buf[..tail.len()].copy_from_slice(tail);
        u64::from_le_bytes(buf)
    };
    let mask = if bit_width == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << u32::from(bit_width)) - 1
    };
    low_u32((word >> shift) & mask)
}

/// Read a single lane (`0..group_len`) from a parsed FOR mini-block group in `O(1)` without
/// unpacking all 64 lanes.
#[inline]
pub(super) fn read_group_lane(group: ParsedGroup<'_>, lane: usize) -> u32 {
    if group.bit_width == 0 {
        return group.value_min;
    }
    if let Some(indices) = group.sparse_indices {
        let lane_u8 = narrow::<u8, _>(lane);
        return match indices.binary_search(&lane_u8) {
            Ok(pos) => group.value_min + read_lsb_u32(group.packed, group.bit_width, pos),
            Err(_) => group.value_min,
        };
    }
    group.value_min + read_lsb_u32(group.packed, group.bit_width, lane)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_group(bytes: &[u8], count: usize) -> Result<Vec<u32>, FrseError> {
        let mut reader = WireReader::new(bytes);
        let group = parse_group(&mut reader, count)?;
        reader.finish()?;
        let mut out = [0u32; PACKED_GROUP_SIZE];
        unpack_group_checked::<true>(group, count, &mut out)?;
        Ok(out[..count].to_vec())
    }

    #[test]
    fn packed_group_every_bit_width_and_partial_lengths() {
        const LENGTHS: [usize; 12] = [2, 3, 4, 7, 8, 9, 15, 16, 31, 32, 63, 64];
        for bit_width in 0u32..=32 {
            let delta_max = if bit_width == 0 {
                0
            } else if bit_width == 32 {
                u32::MAX
            } else {
                (1u32 << bit_width) - 1
            };
            let base = if bit_width == 32 { 0 } else { 17 };
            for &len in &LENGTHS {
                let values: Vec<u32> = (0..len)
                    .map(|i| match i {
                        0 => base,
                        1 => base + delta_max,
                        _ => base + (narrow::<u32, _>(i).wrapping_mul(2_654_435_761) & delta_max),
                    })
                    .collect();
                let mut wire = Vec::new();
                write_packed_group(&values, &mut wire);
                let mut counter = CountingSink::default();
                write_packed_group(&values, &mut counter);
                assert_eq!(counter.written_bytes(), wire.len() as u64);
                let decoded = decode_group(&wire, len).expect("group roundtrip");
                assert_eq!(decoded, values, "bw={bit_width} len={len}");
            }
        }
    }

    #[test]
    fn packed_group_rejects_bad_bit_width_non_canonical_padding_and_overflow() {
        assert!(matches!(
            decode_group(&[33], 1),
            Err(FrseError::CorruptBlock {
                detail: "packed integer bit_width out of range"
            })
        ));
        assert!(matches!(
            decode_group(&[0x40, 0], 1),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer base width"
            })
        ));
        assert!(matches!(
            decode_group(&[0x80, 5, 0], 2),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer base width"
            })
        ));
        assert!(matches!(
            decode_group(&[0x02, 0b0000_0100], 2),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer group: width not minimal"
            })
        ));
        assert!(matches!(
            decode_group(&[0x02, 0b0000_1001], 2),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical packed integer group: base is not the minimum"
            })
        ));
        assert!(matches!(
            decode_group(&[0x01, 0b0000_0110], 2),
            Err(FrseError::CorruptBlock {
                detail: "packed integer group has non-zero padding bits"
            })
        ));
        let mut overflow_group = vec![1u8 | (3u8 << 6)];
        overflow_group.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow_group.push(0b10);
        assert!(matches!(
            decode_group(&overflow_group, 2),
            Err(FrseError::CorruptBlock {
                detail: "packed integer value overflow"
            })
        ));
    }

    #[test]
    fn packed_group_sparse_roundtrip_and_rejections() {
        let mut values = vec![500u32; 64];
        values[3] = 500 + 70_000;
        values[50] = 500 + 1024;
        let mut wire = Vec::new();
        write_packed_group(&values, &mut wire);
        assert_eq!(wire[0] & 0x3F, SPARSE_GROUP_BIT_WIDTH_TAG);
        assert_eq!(decode_group(&wire, 64).expect("sparse roundtrip"), values);

        assert!(decode_group(&[SPARSE_GROUP_BIT_WIDTH_TAG, 0, 8], 64).is_err());
        assert!(decode_group(&[SPARSE_GROUP_BIT_WIDTH_TAG, 2, 8, 5, 5, 200, 100], 64).is_err());
        assert!(decode_group(&[SPARSE_GROUP_BIT_WIDTH_TAG, 1, 8, 64, 200], 64).is_err());
        assert!(decode_group(&[SPARSE_GROUP_BIT_WIDTH_TAG, 2, 8, 1, 2, 0, 200], 64).is_err());
        assert!(
            decode_group(
                &[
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
                    0xFF
                ],
                64
            )
            .is_err()
        );
        let mut non_canon_dense = vec![0u8; 1 + 64];
        non_canon_dense[0] = 8;
        non_canon_dense[1 + 7] = 200;
        assert!(matches!(
            decode_group(&non_canon_dense, 64),
            Err(FrseError::CorruptBlock {
                detail: "non-canonical dense packed integer group should use sparse encoding"
            })
        ));
    }
}
