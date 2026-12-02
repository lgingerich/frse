//! Checked wire-format reader, single-source-of-truth writer sink, and compact integer helpers.
//!
//! All untrusted deserialization flows through [`WireReader`], which uses checked arithmetic
//! and validates slice bounds *before* allocating memory so malformed inputs always return a
//! typed [`WireError`] rather than panicking or causing unbounded allocations.
//!
//! All serialization flows through [`WireSink`], implemented by both `Vec<u8>` and
//! [`CountingSink`], so exact wire-size accounting can never drift from `to_bytes()`.

use super::errors::WireError;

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
    pub(crate) fn ensure_remaining(&self, len: usize) -> Result<(), WireError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(WireError::Corrupt {
                detail: "wire offset overflow",
            });
        };
        if end > self.buf.len() {
            return Err(WireError::Truncated {
                expected: end,
                actual: self.buf.len(),
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        self.ensure_remaining(len)?;
        let start = self.pos;
        self.pos += len;
        Ok(&self.buf[start..self.pos])
    }

    #[inline]
    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let slice = self.read_bytes(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8, WireError> {
        let [b] = self.read_array::<1>()?;
        Ok(b)
    }

    #[inline]
    pub(crate) fn read_u16_le(&mut self) -> Result<u16, WireError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub(crate) fn read_u32_le(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub(crate) fn read_u64_le(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Ensure all bytes in the input buffer have been consumed.
    #[inline]
    pub(crate) fn finish(self) -> Result<(), WireError> {
        let rem = self.remaining();
        if rem != 0 {
            return Err(WireError::TrailingBytes { remaining: rem });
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

/// Read `count` compactly encoded `u16` values (`width` in `{1, 2}`).
pub(crate) fn read_compact_u16_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u16>, WireError> {
    let width = reader.read_u8()?;
    let byte_width = match width {
        1 | 2 => usize::from(width),
        other => {
            return Err(WireError::InvalidTag {
                field: "compact_u16_width",
                tag: other,
            });
        }
    };
    let byte_len = count.checked_mul(byte_width).ok_or(WireError::Corrupt {
        detail: "compact u16 byte length overflow",
    })?;
    let raw = reader.read_bytes(byte_len)?;
    let mut vals = Vec::with_capacity(count);
    if byte_width == 1 {
        vals.extend(raw.iter().map(|&b| u16::from(b)));
    } else {
        for c in raw.as_chunks::<2>().0 {
            vals.push(u16::from_le_bytes(*c));
        }
    }
    Ok(vals)
}

/// Read `count` compactly encoded `u32` values, validating width tag and bounds before allocation.
pub(crate) fn read_compact_u32_slice(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, WireError> {
    let width = reader.read_u8()?;
    let byte_width = match width {
        1 | 2 | 4 => usize::from(width),
        other => {
            return Err(WireError::InvalidTag {
                field: "compact_u32_width",
                tag: other,
            });
        }
    };
    let byte_len = count.checked_mul(byte_width).ok_or(WireError::Corrupt {
        detail: "compact u32 byte length overflow",
    })?;
    let raw = reader.read_bytes(byte_len)?;

    let mut vals = Vec::with_capacity(count);
    match byte_width {
        1 => vals.extend(raw.iter().map(|&b| u32::from(b))),
        2 => {
            for c in raw.as_chunks::<2>().0 {
                vals.push(u32::from(u16::from_le_bytes(*c)));
            }
        }
        4 => {
            for c in raw.as_chunks::<4>().0 {
                vals.push(u32::from_le_bytes(*c));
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

/// Read `count` compact element lengths and accumulate them into `count + 1` prefix-sum offsets.
pub(crate) fn read_compact_u32_lens(
    reader: &mut WireReader<'_>,
    count: usize,
) -> Result<Vec<u32>, WireError> {
    let lens = read_compact_u32_slice(reader, count)?;
    let mut offsets = Vec::with_capacity(count + 1);
    offsets.push(0u32);
    let mut acc = 0u32;
    for l in lens {
        acc = acc.checked_add(l).ok_or(WireError::Corrupt {
            detail: "prefix-sum offset overflow",
        })?;
        offsets.push(acc);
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
    fn compact_u32_rejects_bad_width_and_overflow() {
        let mut r = WireReader::new(&[3, 0, 0, 0]);
        assert!(matches!(
            read_compact_u32_slice(&mut r, 1),
            Err(WireError::InvalidTag { tag: 3, .. })
        ));

        let mut buf = Vec::new();
        write_compact_u32_slice(&[u32::MAX, 1], &mut buf);
        let mut r = WireReader::new(&buf);
        assert!(matches!(
            read_compact_u32_lens(&mut r, 2),
            Err(WireError::Corrupt { .. })
        ));
    }
}
