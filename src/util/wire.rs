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
    fn push_byte(&mut self, b: u8);
    fn extend_bytes(&mut self, slice: &[u8]);

    #[inline]
    fn write_u16_le(&mut self, v: u16) {
        self.extend_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u32_le(&mut self, v: u32) {
        self.extend_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64_le(&mut self, v: u64) {
        self.extend_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u128_le(&mut self, v: u128) {
        self.extend_bytes(&v.to_le_bytes());
    }
}

impl WireSink for Vec<u8> {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.push(b);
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
    fn push_byte(&mut self, _b: u8) {
        self.0 += 1;
    }

    #[inline]
    fn extend_bytes(&mut self, slice: &[u8]) {
        self.0 += slice.len();
    }
}

/// Bounds-checked cursor over a serialized byte buffer.
pub(crate) struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    #[inline]
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub(crate) const fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// Verify that at least `len` bytes remain without advancing the cursor.
    #[inline]
    pub(crate) fn ensure_remaining(&self, len: usize) -> Result<(), CodecError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(CodecError::CorruptBlock {
                detail: "wire offset overflow",
            });
        };
        if end > self.buf.len() {
            return Err(CodecError::Truncated {
                expected: end,
                actual: self.buf.len(),
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        self.ensure_remaining(len)?;
        let start = self.pos;
        self.pos += len;
        Ok(&self.buf[start..self.pos])
    }

    #[inline]
    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], CodecError> {
        let slice = self.read_bytes(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8, CodecError> {
        let [b] = self.read_array::<1>()?;
        Ok(b)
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
        let rem = self.remaining();
        if rem != 0 {
            return Err(CodecError::TrailingBytes { remaining: rem });
        }
        Ok(())
    }
}

/// Fixed byte width (`1`, `2`, or `4`) used by compact `u16`/`u32` wire slices for a given maximum.
#[inline]
#[must_use]
pub(crate) const fn compact_width(max_val: u32) -> usize {
    if max_val < 256 {
        1
    } else if max_val < 65_536 {
        2
    } else {
        4
    }
}

/// Exact wire byte count written by [`write_compact_u32_lens`] for `count` deltas bounded by
/// `max_val`.
#[inline]
#[must_use]
pub(crate) const fn compact_u32_lens_wire_bytes_for(count: usize, max_val: u32) -> usize {
    1 + count * compact_width(max_val)
}

/// Exact wire byte count written by [`write_compact_u32_lens`] for `offsets`.
#[inline]
#[must_use]
pub(crate) fn compact_u32_lens_wire_bytes(offsets: &[u32]) -> usize {
    let count = offsets.len().saturating_sub(1);
    let max_l = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    compact_u32_lens_wire_bytes_for(count, max_l)
}

/// Write a slice of `u32` values using the smallest fixed byte width (`1`, `2`, or `4`).
pub(crate) fn write_compact_u32_slice(vals: &[u32], out: &mut impl WireSink) {
    let max_v = vals.iter().copied().max().unwrap_or(0);
    match compact_width(max_v) {
        1 => {
            out.push_byte(1);
            for &v in vals {
                out.push_byte(v as u8);
            }
        }
        2 => {
            out.push_byte(2);
            for &v in vals {
                out.write_u16_le(v as u16);
            }
        }
        _ => {
            out.push_byte(4);
            for &v in vals {
                out.write_u32_le(v);
            }
        }
    }
}

/// Write a slice of `u16` values using `1` or `2` bytes per element.
pub(crate) fn write_compact_u16_slice(vals: &[u16], out: &mut impl WireSink) {
    let max_v = vals.iter().copied().max().unwrap_or(0);
    if max_v < 256 {
        out.push_byte(1);
        for &v in vals {
            out.push_byte(v as u8);
        }
    } else {
        out.push_byte(2);
        for &v in vals {
            out.write_u16_le(v);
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
            let p = idx * 2;
            u32::from(u16::from_le_bytes([raw[p], raw[p + 1]]))
        }
        _ => {
            let p = idx * 4;
            u32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]])
        }
    }
}

/// Read `count` compactly encoded `u16` values (`width` in `{1, 2}`), enforcing minimal width.
pub(crate) fn read_compact_u16_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u16>, CodecError> {
    let (width, raw) = borrow_compact_u16_slice(reader, count)?;
    let mut vals = Vec::with_capacity(count);
    if width == 1 {
        vals.extend(raw.iter().map(|&b| u16::from(b)));
    } else {
        let mut acc_or = 0u16;
        for c in raw.as_chunks::<2>().0 {
            let v = u16::from_le_bytes(*c);
            acc_or |= v;
            vals.push(v);
        }
        if acc_or < 256 {
            return Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width",
            });
        }
    }
    Ok(vals)
}

/// Read `count` compactly encoded `u32` values, validating width tag, bounds, and minimal width.
pub(crate) fn read_compact_u32_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, CodecError> {
    let (width, raw) = borrow_compact_u32_slice(reader, count)?;
    let mut vals = Vec::with_capacity(count);
    match width {
        1 => vals.extend(raw.iter().map(|&b| u32::from(b))),
        2 => {
            let mut acc_or = 0u32;
            for c in raw.as_chunks::<2>().0 {
                let v = u32::from(u16::from_le_bytes(*c));
                acc_or |= v;
                vals.push(v);
            }
            if acc_or < 256 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        4 => {
            let mut acc_or = 0u32;
            for c in raw.as_chunks::<4>().0 {
                let v = u32::from_le_bytes(*c);
                acc_or |= v;
                vals.push(v);
            }
            if acc_or < 65_536 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        _ => unreachable!(),
    }
    Ok(vals)
}

/// Write prefix-sum offsets as compact element lengths (`offsets[i + 1] - offsets[i]`).
pub(crate) fn write_compact_u32_lens(offsets: &[u32], out: &mut impl WireSink) {
    let max_l = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    match compact_width(max_l) {
        1 => {
            out.push_byte(1);
            for w in offsets.windows(2) {
                out.push_byte((w[1] - w[0]) as u8);
            }
        }
        2 => {
            out.push_byte(2);
            for w in offsets.windows(2) {
                out.write_u16_le((w[1] - w[0]) as u16);
            }
        }
        _ => {
            out.push_byte(4);
            for w in offsets.windows(2) {
                out.write_u32_le(w[1] - w[0]);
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
    let cap = count.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "prefix-sum offset count overflow",
    })?;
    let mut offsets = Vec::with_capacity(cap);
    offsets.push(0u32);
    let mut acc = 0u32;
    match width {
        1 => {
            for &b in raw {
                acc = acc
                    .checked_add(u32::from(b))
                    .ok_or(CodecError::CorruptBlock {
                        detail: "prefix-sum offset overflow",
                    })?;
                offsets.push(acc);
            }
        }
        2 => {
            let mut acc_or = 0u32;
            for c in raw.as_chunks::<2>().0 {
                let l = u32::from(u16::from_le_bytes(*c));
                acc_or |= l;
                acc = acc.checked_add(l).ok_or(CodecError::CorruptBlock {
                    detail: "prefix-sum offset overflow",
                })?;
                offsets.push(acc);
            }
            if acc_or < 256 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-canonical compact integer width",
                });
            }
        }
        4 => {
            let mut acc_or = 0u32;
            for c in raw.as_chunks::<4>().0 {
                let l = u32::from_le_bytes(*c);
                acc_or |= l;
                acc = acc.checked_add(l).ok_or(CodecError::CorruptBlock {
                    detail: "prefix-sum offset overflow",
                })?;
                offsets.push(acc);
            }
            if acc_or < 65_536 {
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
        for vals in [
            vec![],
            vec![0u32, 1, 255],
            vec![0u32, 256, 65_535],
            vec![0u32, 65_536, 1_000_000],
        ] {
            let mut buf = Vec::new();
            write_compact_u32_slice(&vals, &mut buf);
            let mut counter = CountingSink::default();
            write_compact_u32_slice(&vals, &mut counter);
            assert_eq!(buf.len(), counter.0);
            let mut r = WireReader::new(&buf);
            let Ok(decoded) = read_compact_u32_slice(&mut r, vals.len()) else {
                panic!("read_compact_u32_slice should succeed");
            };
            assert_eq!(decoded, vals);
            assert!(r.finish().is_ok());
        }
    }

    #[test]
    fn compact_u32_rejects_bad_width_non_canonical_and_overflow() {
        let mut r = WireReader::new(&[3, 0, 0, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut r, 1),
            Err(CodecError::InvalidTag { tag: 3, .. })
        ));

        let mut r = WireReader::new(&[2, 5, 0, 10, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut r, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));
        let mut r = WireReader::new(&[2, 5, 0, 10, 0]);
        assert!(matches!(
            read_compact_u32_lens(&mut r, 2),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));
        let mut r = WireReader::new(&[4, 0, 1, 0, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut r, 1),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));
        let mut r = WireReader::new(&[2, 7, 0]);
        assert!(matches!(
            read_compact_u16_slice(&mut r, 1),
            Err(CodecError::CorruptBlock {
                detail: "non-canonical compact integer width"
            })
        ));

        let mut buf = Vec::new();
        write_compact_u32_slice(&[u32::MAX, 1], &mut buf);
        let mut r = WireReader::new(&buf);
        assert!(matches!(
            read_compact_u32_lens(&mut r, 2),
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
