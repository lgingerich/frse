//! Checked wire-format reader, single-source-of-truth writer sink, and compact integer helpers.
//!
//! All untrusted deserialization flows through [`WireReader`], which uses checked arithmetic
//! and validates slice bounds *before* allocating memory so malformed inputs always return a
//! typed [`CodecError`] rather than panicking or causing unbounded allocations.
//!
//! All serialization flows through [`WireSink`], implemented by both `Vec<u8>` and
//! [`CountingSink`], so exact wire-size accounting can never drift from `to_bytes()`.

use crate::errors::CodecError;

/// Byte sink shared by `to_bytes()` (`Vec<u8>`) and exact byte counting ([`CountingSink`]).
pub(crate) trait WireSink {
    fn push_byte(&mut self, byte: u8);
    fn extend_bytes(&mut self, slice: &[u8]);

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
}

/// Zero-allocation [`WireSink`] that counts exact serialized wire bytes.
#[derive(Default)]
pub(crate) struct CountingSink(pub(crate) usize);

impl WireSink for CountingSink {
    #[inline]
    fn push_byte(&mut self, _byte: u8) {
        self.0 += 1;
    }

    #[inline]
    fn extend_bytes(&mut self, slice: &[u8]) {
        self.0 += slice.len();
    }
}

/// Bounds-checked cursor over a serialized byte buffer.
pub(crate) struct WireReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    #[inline]
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    pub(crate) const fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    /// Verify that at least `len` bytes remain without advancing the cursor.
    #[inline]
    pub(crate) fn ensure_remaining(&self, len: usize) -> Result<(), CodecError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(CodecError::CorruptBlock {
                detail: "wire offset overflow",
            });
        };
        if end > self.bytes.len() {
            return Err(CodecError::Truncated {
                expected: end,
                actual: self.bytes.len(),
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        self.ensure_remaining(len)?;
        let start = self.pos;
        self.pos += len;
        Ok(&self.bytes[start..self.pos])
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
            return Err(CodecError::TrailingBytes { remaining });
        }
        Ok(())
    }
}

/// Fixed byte width (`1`, `2`, or `4`) used by compact `u16`/`u32` wire slices for a given maximum.
#[inline]
#[must_use]
pub(crate) const fn compact_width(max_value: u32) -> usize {
    if max_value < 256 {
        1
    } else if max_value < 65_536 {
        2
    } else {
        4
    }
}

/// Exact wire byte count written by [`write_compact_u32_lens`] for `count` deltas bounded by
/// `max_value`.
#[inline]
#[must_use]
pub(crate) const fn compact_u32_lens_wire_bytes_for(count: usize, max_value: u32) -> usize {
    1 + count * compact_width(max_value)
}

/// Exact wire byte count written by [`write_compact_u32_lens`] for `offsets`.
#[inline]
#[must_use]
pub(crate) fn compact_u32_lens_wire_bytes(offsets: &[u32]) -> usize {
    let count = offsets.len().saturating_sub(1);
    let max_len = offsets
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .max()
        .unwrap_or(0);
    compact_u32_lens_wire_bytes_for(count, max_len)
}

/// Write a slice of `u32` values using the smallest fixed byte width (`1`, `2`, or `4`).
pub(crate) fn write_compact_u32_slice(values: &[u32], out: &mut impl WireSink) {
    let max_value = values.iter().copied().max().unwrap_or(0);
    match compact_width(max_value) {
        1 => {
            out.push_byte(1);
            for &value in values {
                out.push_byte(value as u8);
            }
        }
        2 => {
            out.push_byte(2);
            for &value in values {
                out.write_u16_le(value as u16);
            }
        }
        _ => {
            out.push_byte(4);
            for &value in values {
                out.write_u32_le(value);
            }
        }
    }
}

/// Write a slice of `u16` values using `1` or `2` bytes per element.
pub(crate) fn write_compact_u16_slice(values: &[u16], out: &mut impl WireSink) {
    let max_value = values.iter().copied().max().unwrap_or(0);
    if max_value < 256 {
        out.push_byte(1);
        for &value in values {
            out.push_byte(value as u8);
        }
    } else {
        out.push_byte(2);
        for &value in values {
            out.write_u16_le(value);
        }
    }
}

/// Borrow the raw `(byte_width, payload_slice)` of a compact `u16` slice in `O(1)` without
/// decoding elements (used by zero-copy `FrseBlockRef`).
pub(crate) fn borrow_compact_u16_slice<'a>(
    reader: &mut WireReader<'a>,
    count: usize,
) -> Result<(u8, &'a [u8]), CodecError> {
    let width = reader.read_u8()?;
    let byte_width = match width {
        1 | 2 => usize::from(width),
        other => {
            return Err(CodecError::InvalidTag {
                field: "compact_u16_width",
                tag: other,
            });
        }
    };
    let byte_len = count
        .checked_mul(byte_width)
        .ok_or(CodecError::CorruptBlock {
            detail: "compact u16 byte length overflow",
        })?;
    let raw = reader.read_bytes(byte_len)?;
    Ok((width, raw))
}

/// Borrow the raw `(byte_width, payload_slice)` of a compact `u32` slice in `O(1)` without
/// decoding elements (used by zero-copy `FrseBlockRef`).
pub(crate) fn borrow_compact_u32_slice<'a>(
    reader: &mut WireReader<'a>,
    count: usize,
) -> Result<(u8, &'a [u8]), CodecError> {
    let width = reader.read_u8()?;
    let byte_width = match width {
        1 | 2 | 4 => usize::from(width),
        other => {
            return Err(CodecError::InvalidTag {
                field: "compact_u32_width",
                tag: other,
            });
        }
    };
    let byte_len = count
        .checked_mul(byte_width)
        .ok_or(CodecError::CorruptBlock {
            detail: "compact u32 byte length overflow",
        })?;
    let raw = reader.read_bytes(byte_len)?;
    Ok((width, raw))
}

/// Read the `idx`-th element of a borrowed compact `u32` wire slice in strict `O(1)` time.
#[inline(always)]
pub(crate) fn read_compact_u32_at(width: u8, raw: &[u8], idx: usize) -> u32 {
    match width {
        1 => u32::from(raw[idx]),
        2 => {
            let byte_offset = idx * 2;
            u32::from(u16::from_le_bytes([raw[byte_offset], raw[byte_offset + 1]]))
        }
        _ => {
            let byte_offset = idx * 4;
            u32::from_le_bytes([
                raw[byte_offset],
                raw[byte_offset + 1],
                raw[byte_offset + 2],
                raw[byte_offset + 3],
            ])
        }
    }
}

/// Read `count` compactly encoded `u16` values (`width` in `{1, 2}`), enforcing minimal width.
pub(crate) fn read_compact_u16_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u16>, CodecError> {
    let (width, raw) = borrow_compact_u16_slice(reader, count)?;
    let mut values = Vec::with_capacity(count);
    if width == 1 {
        values.extend(raw.iter().map(|&byte| u16::from(byte)));
    } else {
        let mut or_accum = 0u16;
        for chunk in raw.as_chunks::<2>().0 {
            let value = u16::from_le_bytes(*chunk);
            or_accum |= value;
            values.push(value);
        }
        if or_accum < 256 {
            return Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width",
            });
        }
    }
    Ok(values)
}

/// Read `count` compactly encoded `u32` values, validating width tag, bounds, and minimal width.
pub(crate) fn read_compact_u32_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    let (width, raw) = borrow_compact_u32_slice(reader, count)?;
    let mut values = Vec::with_capacity(count);
    match width {
        1 => values.extend(raw.iter().map(|&byte| u32::from(byte))),
        2 => {
            let mut or_accum = 0u32;
            for chunk in raw.as_chunks::<2>().0 {
                let value = u32::from(u16::from_le_bytes(*chunk));
                or_accum |= value;
                values.push(value);
            }
            if or_accum < 256 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        4 => {
            let mut or_accum = 0u32;
            for chunk in raw.as_chunks::<4>().0 {
                let value = u32::from_le_bytes(*chunk);
                or_accum |= value;
                values.push(value);
            }
            if or_accum < 65_536 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        _ => unreachable!(),
    }
    Ok(values)
}

/// Write prefix-sum offsets as compact element lengths (`offsets[i + 1] - offsets[i]`).
pub(crate) fn write_compact_u32_lens(offsets: &[u32], out: &mut impl WireSink) {
    let max_len = offsets
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .max()
        .unwrap_or(0);
    match compact_width(max_len) {
        1 => {
            out.push_byte(1);
            for pair in offsets.windows(2) {
                out.push_byte((pair[1] - pair[0]) as u8);
            }
        }
        2 => {
            out.push_byte(2);
            for pair in offsets.windows(2) {
                out.write_u16_le((pair[1] - pair[0]) as u16);
            }
        }
        _ => {
            out.push_byte(4);
            for pair in offsets.windows(2) {
                out.write_u32_le(pair[1] - pair[0]);
            }
        }
    }
}

/// Read `count` compact element lengths and accumulate them directly into `count + 1`
/// prefix-sum offsets, enforcing minimal width in a single pass.
pub(crate) fn read_compact_u32_lens(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    let (width, raw) = borrow_compact_u32_slice(reader, count)?;
    let offset_count = count.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "prefix-sum offset count overflow",
    })?;
    let mut offsets = Vec::with_capacity(offset_count);
    offsets.push(0u32);
    let mut running_offset = 0u32;
    match width {
        1 => {
            for &byte in raw {
                running_offset = running_offset.checked_add(u32::from(byte)).ok_or(
                    CodecError::CorruptBlock {
                        detail: "prefix-sum offset overflow",
                    },
                )?;
                offsets.push(running_offset);
            }
        }
        2 => {
            let mut or_accum = 0u32;
            for chunk in raw.as_chunks::<2>().0 {
                let elem_len = u32::from(u16::from_le_bytes(*chunk));
                or_accum |= elem_len;
                running_offset =
                    running_offset
                        .checked_add(elem_len)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "prefix-sum offset overflow",
                        })?;
                offsets.push(running_offset);
            }
            if or_accum < 256 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        4 => {
            let mut or_accum = 0u32;
            for chunk in raw.as_chunks::<4>().0 {
                let elem_len = u32::from_le_bytes(*chunk);
                or_accum |= elem_len;
                running_offset =
                    running_offset
                        .checked_add(elem_len)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "prefix-sum offset overflow",
                        })?;
                offsets.push(running_offset);
            }
            if or_accum < 65_536 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        _ => unreachable!(),
    }
    Ok(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_u32_roundtrip_all_widths() {
        for values in [
            vec![],
            vec![0u32, 1, 255],
            vec![0u32, 256, 65_535],
            vec![0u32, 65_536, 1_000_000],
        ] {
            let mut buf = Vec::new();
            write_compact_u32_slice(&values, &mut buf);
            let mut counter = CountingSink::default();
            write_compact_u32_slice(&values, &mut counter);
            assert_eq!(buf.len(), counter.0);
            let mut reader = WireReader::new(&buf);
            let Ok(decoded) = read_compact_u32_slice(&mut reader, values.len()) else {
                panic!("read_compact_u32_slice should succeed");
            };
            assert_eq!(decoded, values);
            assert!(reader.finish().is_ok());
        }
    }

    #[test]
    fn compact_u32_rejects_bad_width_non_canonical_and_overflow() {
        let mut reader = WireReader::new(&[3, 0, 0, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut reader, 1),
            Err(CodecError::InvalidTag { tag: 3, .. })
        ));

        let mut reader = WireReader::new(&[2, 5, 0, 10, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));
        let mut reader = WireReader::new(&[2, 5, 0, 10, 0]);
        assert!(matches!(
            read_compact_u32_lens(&mut reader, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));
        let mut reader = WireReader::new(&[4, 0, 1, 0, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut reader, 1),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));
        let mut reader = WireReader::new(&[2, 7, 0]);
        assert!(matches!(
            read_compact_u16_slice(&mut reader, 1),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));

        let mut buf = Vec::new();
        write_compact_u32_slice(&[u32::MAX, 1], &mut buf);
        let mut reader = WireReader::new(&buf);
        assert!(matches!(
            read_compact_u32_lens(&mut reader, 2),
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
