//! Bounded-alphabet portable-SIMD radix codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`)
//! with optional PFOR-style sparse exception patching ([`RadixExceptions`]).
//!
//! Submodules:
//! - [`encode`]: Sample telemetry, alphabet/skeleton discovery, and PFOR-patched row encoding.
//! - [`decode`]: Preloaded-register `fearless_simd` nibble, skeleton, and 6-bit decoders.
//! - [`query`]: Compressed-domain `Nibble16` SIMD pre-filtering and exact substring matching.

mod decode;
mod encode;
mod query;

pub(crate) use decode::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
pub(crate) use encode::{
    PforCounted, PforSizes, RADIX64_DISTINCT_BYTES_MAX, Radix4Candidate, Radix64Candidate,
    RadixEncoded, RadixSample, count_with_pfor_exceptions, discover_radix64_sample,
    encode_with_pfor_exceptions, radix64_beats_ceiling, refine_radix64_alphabet,
};
pub(crate) use query::{NibbleNeedleSimd, nibble16_compressed_contains_simd};

use crate::errors::FrseError;
use crate::util::bitmap::{BYTE_BIT_MASK, BYTE_SHIFT};
use crate::util::bytes::mask_popcount;
use crate::util::wire::{
    CountingSink, WireReader, WireSink, read_packed_u32_lens, try_for_each_packed_u32_group,
    write_packed_u32_lens, write_packed_u32_slice,
};
use crate::util::{narrow, u64_to_usize};

/// `inverse` entry for a byte outside the alphabet (every real digit is below 64).
pub(crate) const NO_DIGIT: u8 = u8::MAX;

/// Mask of one 4-bit `Nibble16` / `SkeletonNibble16` digit. Digits pack low nibble first, so
/// `packed_byte & NIBBLE_DIGIT_MASK` is the first of the two digits a byte holds.
pub(crate) const NIBBLE_DIGIT_MASK: u8 = 0x0F;
/// Mask of one 6-bit `Radix64` digit. Digits pack least significant bits first, so
/// `packed_byte & RADIX64_DIGIT_MASK` is the first digit of a packed group.
pub(crate) const RADIX64_DIGIT_MASK: u8 = 0x3F;

/// Bounded `N`-byte alphabet (`16` for 4-bit nibbles, `64` for 6-bit radix) with inverse LUT
/// (`255` = absent).
#[derive(Debug, Clone)]
///
/// Fields are private: [`Alphabet::from_parts`] is the one constructor and asserts that `inverse`
/// agrees with `digit_bytes`.
pub(crate) struct Alphabet<const N: usize> {
    digit_bytes: [u8; N],
    inverse: [u8; 256],
}

pub(crate) type Alphabet16 = Alphabet<16>;
pub(crate) type Alphabet64 = Alphabet<64>;

impl<const N: usize> Alphabet<N> {
    /// Bytes [`Self::write_wire`] writes: the `N` digit bytes.
    pub(crate) const WIRE_LEN: usize = N;

    /// The one constructor. Asserts (O(256), once per alphabet) that every mapped byte's
    /// `inverse` entry names a digit that decodes back to that byte.
    fn from_parts(digit_bytes: [u8; N], inverse: [u8; 256]) -> Self {
        for (byte, &digit) in inverse.iter().enumerate() {
            if digit != NO_DIGIT {
                assert_eq!(
                    digit_bytes
                        .get(usize::from(digit))
                        .map(|&digit_byte| usize::from(digit_byte)),
                    Some(byte),
                    "inverse maps each alphabet byte to a digit that decodes back to it"
                );
            }
        }
        Self {
            digit_bytes,
            inverse,
        }
    }

    #[must_use]
    pub(crate) fn from_digit_bytes(digit_bytes: [u8; N]) -> Self {
        let mut inverse = [NO_DIGIT; 256];
        for (digit, &byte) in digit_bytes.iter().enumerate() {
            if inverse[usize::from(byte)] == NO_DIGIT {
                inverse[usize::from(byte)] = narrow(digit);
            }
        }
        Self::from_parts(digit_bytes, inverse)
    }

    /// Digit index -> byte.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn digit_bytes(&self) -> &[u8; N] {
        &self.digit_bytes
    }

    /// True iff every byte in this alphabet is ASCII (`<= 0x7F`).
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.digit_bytes.is_ascii()
    }

    /// Byte -> digit index ([`NO_DIGIT`] when the byte is not in the alphabet).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn inverse(&self) -> &[u8; 256] {
        &self.inverse
    }

    #[must_use]
    pub(crate) fn from_mask(mask: [u64; 4]) -> Self {
        assert!(
            mask_popcount(mask) as usize <= N,
            "radix discovery caps the alphabet mask at N bytes"
        );
        let mut digit_bytes = [0u8; N];
        let mut inverse = [NO_DIGIT; 256];
        let mut digit = 0usize;
        for byte in 0u8..=u8::MAX {
            if ((mask[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
                digit_bytes[digit] = byte;
                inverse[usize::from(byte)] = narrow(digit);
                digit += 1;
            }
        }
        Self::from_parts(digit_bytes, inverse)
    }

    /// True iff `byte` (or its opposite ASCII case) belongs to this alphabet.
    #[inline(always)]
    #[must_use]
    pub(crate) fn contains_ignore_ascii_case(&self, byte: u8) -> bool {
        self.inverse[usize::from(byte)] != NO_DIGIT
            || (byte.is_ascii_alphabetic() && self.inverse[usize::from(byte ^ 0x20)] != NO_DIGIT)
    }

    /// True iff every byte in `slice` belongs to this alphabet.
    #[inline]
    #[must_use]
    pub(crate) fn covers(&self, slice: &[u8]) -> bool {
        slice
            .iter()
            .all(|&byte| self.inverse[usize::from(byte)] != NO_DIGIT)
    }

    /// True iff every byte in `slice` belongs to this alphabet, matching ASCII letters
    /// case-insensitively.
    #[inline]
    #[must_use]
    pub(crate) fn covers_ignore_ascii_case(&self, slice: &[u8]) -> bool {
        slice
            .iter()
            .all(|&byte| self.contains_ignore_ascii_case(byte))
    }

    /// Leading run of pairwise-distinct entries in `digit_bytes` (number of canonical digits).
    #[must_use]
    pub(crate) fn digits(&self) -> usize {
        let mut seen = [false; 256];
        self.digit_bytes
            .iter()
            .take_while(|&&byte| !std::mem::replace(&mut seen[usize::from(byte)], true))
            .count()
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.extend_bytes(&self.digit_bytes);
    }

    /// Validate `raw` (`raw.len() == N`) and return `(digits, byte_mask)` for the leading
    /// pairwise-distinct digits (`1..=N`), rejecting non-zero padding entries after the first
    /// duplicate.
    fn validate_wire_slice(raw: &[u8]) -> Result<(usize, [u64; 4]), FrseError> {
        assert_eq!(raw.len(), N, "alphabet wire slice has exactly N bytes");
        let mut mask = [0u64; 4];
        let mut digits = 0usize;
        while digits < N {
            let byte = raw[digits];
            let bit = 1u64 << (byte & 63);
            let word = &mut mask[usize::from(byte >> 6)];
            if (*word & bit) != 0 {
                break;
            }
            *word |= bit;
            digits += 1;
        }
        assert!(digits >= 1, "the first digit byte is never a duplicate");
        if raw[digits..].iter().any(|&byte| byte != 0) {
            return Err(FrseError::CorruptBlock {
                detail: "alphabet has non-zero entries after first duplicate",
            });
        }
        Ok((digits, mask))
    }

    /// Validate the canonical wire alphabet and return its 256-bit presence mask with zero heap
    /// allocation.
    pub(crate) fn read_wire_mask(reader: &mut WireReader<'_>) -> Result<[u64; 4], FrseError> {
        let raw = reader.read_bytes(N)?;
        let (_digits, mask) = Self::validate_wire_slice(raw)?;
        Ok(mask)
    }

    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, FrseError> {
        let digit_bytes = reader.read_array::<N>()?;
        let _ = Self::validate_wire_slice(&digit_bytes)?;
        Ok(Self::from_digit_bytes(digit_bytes))
    }
}

impl Alphabet16 {
    /// Decode the single byte at logical character index `char_index` directly from a 4-bit nibble
    /// slice.
    #[inline(always)]
    #[must_use]
    pub(crate) fn byte_at(&self, compressed: &[u8], char_index: usize) -> u8 {
        let nibble = (compressed[char_index >> 1] >> ((char_index & 1) * 4)) & NIBBLE_DIGIT_MASK;
        self.digit_bytes[usize::from(nibble)]
    }

    /// True iff `compressed` (`decoded_len.div_ceil(2)` bytes) holds `decoded_len` canonical 4-bit
    /// digits `< digits`.
    #[must_use]
    pub(crate) fn is_canonical(
        &self,
        compressed: &[u8],
        decoded_len: usize,
        digits: usize,
    ) -> bool {
        assert_eq!(
            compressed.len(),
            decoded_len.div_ceil(2),
            "Nibble16 packed slice has ceil(decoded_len / 2) bytes"
        );
        let full_bytes = decoded_len / 2;
        // Odd length: byte `decoded_len / 2` (floor) holds the last nibble and must pad with 0.
        if decoded_len & 1 == 1 {
            let tail = compressed[full_bytes];
            if tail >> 4 != 0 || usize::from(tail & NIBBLE_DIGIT_MASK) >= digits {
                return false;
            }
        }
        if digits >= 16 {
            return true;
        }
        let limit = narrow::<u8, _>(digits);
        compressed[..full_bytes]
            .iter()
            .all(|&byte| (byte & NIBBLE_DIGIT_MASK) < limit && (byte >> 4) < limit)
    }
}

impl Alphabet64 {
    /// Decode the single byte at logical character index `char_index` directly from a 6-bit packed
    /// slice.
    #[inline(always)]
    #[must_use]
    pub(crate) fn byte_at(&self, compressed: &[u8], char_index: usize) -> u8 {
        let bit_offset = char_index * 6;
        let byte_index = bit_offset >> BYTE_SHIFT;
        let shift = bit_offset & BYTE_BIT_MASK;
        let low = u16::from(compressed[byte_index]);
        // A digit with `shift <= 2` lies wholly in `low`; only then can `byte_index` be the last
        // byte, and the 0 fills bits the `& 0x3F` mask discards. Otherwise the next byte exists.
        let high = u16::from(compressed.get(byte_index + 1).copied().unwrap_or(0));
        let digit = usize::from(((low | (high << 8)) >> shift) & 0x3F);
        self.digit_bytes[digit]
    }

    /// True iff `compressed` (`(decoded_len * 6).div_ceil(8)` bytes) holds `decoded_len` canonical
    /// 6-bit digits `< digits` with zero trailing padding bits.
    #[must_use]
    pub(crate) fn is_canonical(
        &self,
        compressed: &[u8],
        decoded_len: usize,
        digits: usize,
    ) -> bool {
        assert_eq!(
            compressed.len(),
            (decoded_len * 6).div_ceil(8),
            "Radix64 packed slice has ceil(decoded_len * 6 / 8) bytes"
        );
        let tail_bits = (decoded_len * 6) & BYTE_BIT_MASK;
        if tail_bits != 0 && compressed[compressed.len() - 1] >> tail_bits != 0 {
            return false;
        }
        if digits >= 64 {
            return true;
        }
        let limit = narrow::<u8, _>(digits);
        let (chunks, remainder) = compressed.as_chunks::<3>();
        // When `decoded_len % 4 == 3`, the final 3-byte group is in `chunks` with `b2 >> 2 == 0`
        // (verified by the `tail_bits == 2` check above), so checking `d3 < limit` holds whenever
        // `d0 < limit` holds.
        let chunks_ok = chunks.iter().all(|&[b0, b1, b2]| {
            let d0 = b0 & RADIX64_DIGIT_MASK;
            let d1 = (b0 >> 6) | ((b1 & 0x0F) << 2);
            let d2 = (b1 >> 4) | ((b2 & 0x03) << 4);
            let d3 = b2 >> 2;
            d0 < limit && d1 < limit && d2 < limit && d3 < limit
        });
        if !chunks_ok {
            return false;
        }
        match remainder {
            [] => true,
            &[b0] => (b0 & RADIX64_DIGIT_MASK) < limit,
            &[b0, b1] => {
                let d0 = b0 & RADIX64_DIGIT_MASK;
                let d1 = (b0 >> 6) | ((b1 & 0x0F) << 2);
                d0 < limit && d1 < limit
            }
            _ => unreachable!("as_chunks::<3> remainder has length 0, 1, or 2"),
        }
    }
}

/// Uniform interface over fixed-width packed alphabets ([`Alphabet16`] at 4 bits/char and
/// [`Alphabet64`] at 6 bits/char) for shared scalar query and first-byte inspection paths.
pub(crate) trait PackedAlphabet {
    /// Decode the single byte at logical character index `char_index` from a packed row payload.
    fn byte_at_index(&self, compressed: &[u8], char_index: usize) -> u8;

    /// Decode the first logical byte directly from the first packed byte (`char_index == 0`).
    fn first_decoded_byte(&self, first_packed_byte: u8) -> u8;

    /// Packed bytes holding the first `char_count` characters of a row.
    fn packed_len(char_count: usize) -> usize;

    /// Leading run of pairwise-distinct entries in `digit_bytes` (number of canonical digits).
    fn canonical_digits(&self) -> usize;

    /// True iff `compressed` holds `decoded_len` canonical digits `< digits` with zero trailing
    /// padding bits.
    fn is_canonical_row(&self, compressed: &[u8], decoded_len: usize, digits: usize) -> bool;

    /// Pack `raw` into `out` if every byte belongs to this alphabet; returns `false` without
    /// writing if any byte is outside it.
    fn try_pack_needle(&self, raw: &[u8], out: &mut Vec<u8>) -> bool;
}

impl PackedAlphabet for Alphabet16 {
    #[inline(always)]
    fn byte_at_index(&self, compressed: &[u8], char_index: usize) -> u8 {
        self.byte_at(compressed, char_index)
    }

    #[inline(always)]
    fn first_decoded_byte(&self, first_packed_byte: u8) -> u8 {
        self.digit_bytes[usize::from(first_packed_byte & NIBBLE_DIGIT_MASK)]
    }

    #[inline(always)]
    fn packed_len(char_count: usize) -> usize {
        char_count.div_ceil(2)
    }

    #[inline]
    fn canonical_digits(&self) -> usize {
        self.digits()
    }

    #[inline]
    fn is_canonical_row(&self, compressed: &[u8], decoded_len: usize, digits: usize) -> bool {
        self.is_canonical(compressed, decoded_len, digits)
    }

    #[inline]
    fn try_pack_needle(&self, raw: &[u8], out: &mut Vec<u8>) -> bool {
        let covered = self.covers(raw);
        if covered {
            self.encode(raw, out);
        }
        covered
    }
}

impl PackedAlphabet for Alphabet64 {
    #[inline(always)]
    fn byte_at_index(&self, compressed: &[u8], char_index: usize) -> u8 {
        self.byte_at(compressed, char_index)
    }

    #[inline(always)]
    fn first_decoded_byte(&self, first_packed_byte: u8) -> u8 {
        self.digit_bytes[usize::from(first_packed_byte & RADIX64_DIGIT_MASK)]
    }

    #[inline(always)]
    fn packed_len(char_count: usize) -> usize {
        (char_count * 6).div_ceil(8)
    }

    #[inline]
    fn canonical_digits(&self) -> usize {
        self.digits()
    }

    #[inline]
    fn is_canonical_row(&self, compressed: &[u8], decoded_len: usize, digits: usize) -> bool {
        self.is_canonical(compressed, decoded_len, digits)
    }

    #[inline]
    fn try_pack_needle(&self, raw: &[u8], out: &mut Vec<u8>) -> bool {
        let covered = self.covers(raw);
        if covered {
            self.encode(raw, out);
        }
        covered
    }
}

/// PFOR-style sparse exception table for block-uniform radix codecs (`SkeletonNibble16`,
/// `Nibble16`, `Radix64`).
///
/// Only allocated and serialized when at least one row violates the block's radix alphabet or
/// skeleton (`HeaderFlags::has_exceptions == true`); clean blocks store `None` at zero overhead.
#[derive(Debug, Clone)]
pub(crate) struct RadixExceptions {
    /// Strictly ascending row IDs (`1 <= row_ids.len() <= row_count`).
    row_ids: Vec<u32>,
    /// Prefix-sum byte offsets into `data` (`row_ids.len() + 1`).
    byte_offsets: Vec<u32>,
    /// Concatenated raw residual bytes for each exception row.
    data: Vec<u8>,
}

impl RadixExceptions {
    /// The one constructor. Asserts the O(1) shape invariants: at least one exception, one
    /// offset per row plus a leading `0`, and the last offset at `data.len()`.
    ///
    /// Ascending `row_ids` and monotonic `offsets` take a scan: the encoder produces both by
    /// construction (rows in order, offsets as running lengths) and the wire reader rejects
    /// violations with typed errors, so they are not repeated here.
    #[must_use]
    pub(crate) fn new(row_ids: Vec<u32>, byte_offsets: Vec<u32>, data: Vec<u8>) -> Self {
        assert!(
            !row_ids.is_empty(),
            "an exception table exists only when some row is an exception"
        );
        assert_eq!(
            byte_offsets.len(),
            row_ids.len() + 1,
            "one data offset per exception row plus the end"
        );
        assert_eq!(byte_offsets[0], 0, "exception data offsets start at 0");
        assert_eq!(
            byte_offsets[row_ids.len()] as usize,
            data.len(),
            "the last exception data offset is the data length"
        );
        Self {
            row_ids,
            byte_offsets,
            data,
        }
    }

    /// Strictly ascending exception row ids.
    #[inline]
    #[must_use]
    pub(crate) fn row_ids(&self) -> &[u32] {
        &self.row_ids
    }

    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.row_ids.len()
    }

    /// True iff every exception payload byte is ASCII (`<= 0x7F`).
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.data.is_ascii()
    }

    #[inline]
    #[must_use]
    pub(crate) fn len_of(&self, exception_index: usize) -> usize {
        (self.byte_offsets[exception_index + 1] - self.byte_offsets[exception_index]) as usize
    }

    /// Raw residual of `row_id` if it is an exception row, or `None` if it is not (a miss is
    /// the normal answer for clean rows, so `.ok()` on the search result is the intended mapping).
    #[inline]
    #[must_use]
    pub(crate) fn get(&self, row_id: u32) -> Option<&[u8]> {
        let index = self.row_ids.binary_search(&row_id).ok()?;
        let start = self.byte_offsets[index] as usize;
        let end = self.byte_offsets[index + 1] as usize;
        Some(&self.data[start..end])
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &[u8])> + '_ {
        self.row_ids
            .iter()
            .enumerate()
            .map(|(exception_index, &row_id)| {
                let start = self.byte_offsets[exception_index] as usize;
                let end = self.byte_offsets[exception_index + 1] as usize;
                (row_id as usize, &self.data[start..end])
            })
    }

    /// Iterate `(row_id, raw_residual)` for all exception rows within `row_range`, using a single
    /// binary search (`partition_point`) to jump to the first exception at or after
    /// `row_range.start`.
    #[inline]
    pub(crate) fn iter_range(
        &self,
        row_range: std::ops::Range<usize>,
    ) -> impl Iterator<Item = (usize, &[u8])> + '_ {
        let start_idx = if row_range.start == 0 {
            0
        } else {
            self.row_ids
                .partition_point(|&id| (id as usize) < row_range.start)
        };
        let end = row_range.end;
        self.row_ids[start_idx..]
            .iter()
            .enumerate()
            .take_while(move |&(_, &row_id)| (row_id as usize) < end)
            .map(move |(offset, &row_id)| {
                let exception_index = start_idx + offset;
                let byte_start = self.byte_offsets[exception_index] as usize;
                let byte_end = self.byte_offsets[exception_index + 1] as usize;
                (row_id as usize, &self.data[byte_start..byte_end])
            })
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn wire_len(&self) -> usize {
        Self::wire_len_of(&self.row_ids, &self.byte_offsets, self.data.len())
    }

    /// Exact [`Self::write_wire`] size of an exception table with these row ids, data offsets,
    /// and `data_len` data bytes, without building the table.
    pub(crate) fn wire_len_of(row_ids: &[u32], byte_offsets: &[u32], data_len: usize) -> usize {
        let mut sink = CountingSink::default();
        Self::write_wire_parts(row_ids, byte_offsets, &mut sink);
        u64_to_usize(sink.written_bytes()) + data_len
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        Self::write_wire_parts(&self.row_ids, &self.byte_offsets, out);
        out.extend_bytes(&self.data);
    }

    /// Everything [`Self::write_wire`] writes except the trailing data bytes.
    fn write_wire_parts(row_ids: &[u32], byte_offsets: &[u32], out: &mut impl WireSink) {
        assert!(
            !row_ids.is_empty(),
            "an exception table is written only when some row is an exception"
        );
        assert_eq!(
            byte_offsets.len(),
            row_ids.len() + 1,
            "one data offset per exception row plus the end"
        );
        out.write_u32_le(narrow(row_ids.len()));
        write_packed_u32_slice(row_ids, out);
        write_packed_u32_lens(byte_offsets, out);
    }

    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        row_count: usize,
    ) -> Result<Self, FrseError> {
        let exception_count = reader.read_u32_le()? as usize;
        if !(1..=row_count).contains(&exception_count) {
            return Err(FrseError::CorruptBlock {
                detail: "radix exception count must be in 1..=num_rows",
            });
        }
        let mut row_ids = Vec::new();
        let mut prev: Option<u32> = None;
        try_for_each_packed_u32_group(reader, exception_count, |group| {
            for &value in group {
                if prev.is_some_and(|p| value <= p) {
                    return Err(FrseError::CorruptBlock {
                        detail: "radix exception row_ids must be strictly ascending",
                    });
                }
                if value as usize >= row_count {
                    return Err(FrseError::CorruptBlock {
                        detail: "radix exception row_id out of bounds",
                    });
                }
                prev = Some(value);
            }
            row_ids.extend_from_slice(group);
            Ok(())
        })?;
        let byte_offsets = read_packed_u32_lens(reader, exception_count)?;
        let total_bytes = byte_offsets[exception_count] as usize;
        let data = reader.read_bytes(total_bytes)?.to_vec();
        Ok(Self::new(row_ids, byte_offsets, data))
    }
}

/// Fixed-length skeleton template: constant delimiter bytes at fixed positions plus variable
/// payload positions packed via [`Alphabet16`] (4 bits/char).
#[derive(Debug, Clone)]
///
/// Fields are private: [`SkeletonTemplate::from_parts`] is the one constructor, asserts the
/// reader's rules, and derives the scatter tables.
pub(crate) struct SkeletonTemplate {
    total_len: u8,
    template_bytes: [u8; 64],
    constant_mask: u64,
    variable_len: u8,
    variable_positions: [u8; 64],
    output_source_indices: [[u8; 16]; 4],
    output_constant_values: [[u8; 16]; 4],
}

impl SkeletonTemplate {
    /// Build precomputed SIMD scatter tables from `(total_len, template_bytes, constant_mask)`.
    #[must_use]
    pub(crate) fn from_parts(total_len: u8, template_bytes: [u8; 64], constant_mask: u64) -> Self {
        assert!(total_len >= 1, "a skeleton row is at least one byte");
        assert!(
            total_len <= 64,
            "constant_mask has one bit per byte of a <= 64-byte row"
        );
        if total_len < 64 {
            assert_eq!(
                constant_mask >> total_len,
                0,
                "constant_mask sets no bits past total_len"
            );
        }
        assert!(
            constant_mask.count_ones() < u32::from(total_len),
            "a skeleton has at least one variable position"
        );
        let mut variable_positions = [0u8; 64];
        let mut variable_len = 0usize;
        let mut output_source_indices = [[64u8; 16]; 4];
        let mut output_constant_values = [[0u8; 16]; 4];

        for (position, &template_byte) in template_bytes
            .iter()
            .enumerate()
            .take(usize::from(total_len))
        {
            let chunk = position / 16;
            let lane = position % 16;
            if ((constant_mask >> position) & 1) != 0 {
                output_source_indices[chunk][lane] = 64;
                output_constant_values[chunk][lane] = template_byte;
            } else {
                output_source_indices[chunk][lane] = narrow(variable_len);
                output_constant_values[chunk][lane] = 0;
                variable_positions[variable_len] = narrow(position);
                variable_len += 1;
            }
        }
        assert_eq!(
            variable_len,
            usize::from(total_len) - constant_mask.count_ones() as usize,
            "every non-constant position below total_len is a variable position"
        );

        Self {
            total_len,
            template_bytes,
            constant_mask,
            variable_len: narrow(variable_len),
            variable_positions,
            output_source_indices,
            output_constant_values,
        }
    }

    /// Row length in bytes (`1..=64`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn total_len(&self) -> u8 {
        self.total_len
    }

    /// Template row: constant bytes at `constant_mask` positions, zero elsewhere.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn template_bytes(&self) -> &[u8; 64] {
        &self.template_bytes
    }

    /// One bit per row byte that is a constant delimiter.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn constant_mask(&self) -> u64 {
        self.constant_mask
    }

    /// Number of variable (packed) positions per row.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn variable_len(&self) -> u8 {
        self.variable_len
    }

    /// Exact [`Self::write_wire`] size.
    #[must_use]
    pub(crate) fn wire_len(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        u64_to_usize(sink.written_bytes())
    }

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.push_byte(self.total_len);
        out.write_u64_le(self.constant_mask);
        let mut remaining_mask = self.constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            out.push_byte(self.template_bytes[position]);
            remaining_mask &= remaining_mask - 1;
        }
    }

    /// Validate and read the `(total_len, constant_mask)` header shared by `read_wire` and
    /// `skip_wire`.
    fn read_wire_header(reader: &mut WireReader<'_>) -> Result<(u8, u64), FrseError> {
        let total_len = reader.read_u8()?;
        if !(1..=64).contains(&total_len) {
            return Err(FrseError::CorruptBlock {
                detail: "skeleton template total_len out of 1..=64 range",
            });
        }
        let constant_mask = reader.read_u64_le()?;
        if total_len < 64 && (constant_mask >> u32::from(total_len)) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "skeleton const_mask sets bits past total_len",
            });
        }
        if constant_mask.count_ones() == u32::from(total_len) {
            return Err(FrseError::CorruptBlock {
                detail: "skeleton template has zero variable positions",
            });
        }
        Ok((total_len, constant_mask))
    }

    /// Validate and skip a serialized `SkeletonTemplate` without constructing its SIMD scatter
    /// tables.
    pub(crate) fn skip_wire(reader: &mut WireReader<'_>) -> Result<(), FrseError> {
        let (_total_len, constant_mask) = Self::read_wire_header(reader)?;
        let constant_count = constant_mask.count_ones() as usize;
        let _ = reader.read_bytes(constant_count)?;
        Ok(())
    }

    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, FrseError> {
        let (total_len, constant_mask) = Self::read_wire_header(reader)?;
        let mut template_bytes = [0u8; 64];
        let mut remaining_mask = constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            template_bytes[position] = reader.read_u8()?;
            remaining_mask &= remaining_mask - 1;
        }
        Ok(Self::from_parts(total_len, template_bytes, constant_mask))
    }

    /// True iff every constant delimiter byte in this skeleton is ASCII (`<= 0x7F`).
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.template_bytes.is_ascii()
    }

    /// True iff `byte` appears as one of this skeleton's constant delimiter bytes.
    #[inline]
    #[must_use]
    pub(crate) fn has_constant_byte(&self, byte: u8) -> bool {
        let mut remaining_mask = self.constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            if self.template_bytes[position] == byte {
                return true;
            }
            remaining_mask &= remaining_mask - 1;
        }
        false
    }

    /// True iff `row` matches this skeleton's exact length, constant delimiters, and variable
    /// 4-bit alphabet `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn matches_row(&self, row: &[u8], alphabet: &Alphabet16) -> bool {
        if row.len() != usize::from(self.total_len) {
            return false;
        }
        let mut remaining_mask = self.constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            if row[position] != self.template_bytes[position] {
                return false;
            }
            remaining_mask &= remaining_mask - 1;
        }
        self.variable_positions[..usize::from(self.variable_len)]
            .iter()
            .all(|&variable_position| {
                alphabet.inverse[usize::from(row[usize::from(variable_position)])] != NO_DIGIT
            })
    }

    /// True iff `prefix` can be a prefix of any row matching this skeleton and `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn matches_prefix(&self, prefix: &[u8], alphabet: &Alphabet16) -> bool {
        if prefix.len() > usize::from(self.total_len) {
            return false;
        }
        for (position, &byte) in prefix.iter().enumerate() {
            // A constant position must hold its template byte; a variable one, an alphabet byte.
            let byte_allowed = if ((self.constant_mask >> position) & 1) != 0 {
                self.template_bytes[position] == byte
            } else {
                alphabet.inverse[usize::from(byte)] != NO_DIGIT
            };
            if !byte_allowed {
                return false;
            }
        }
        true
    }

    /// True iff `suffix` can be a suffix of any row matching this skeleton and `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn matches_suffix(&self, suffix: &[u8], alphabet: &Alphabet16) -> bool {
        let total_len = usize::from(self.total_len);
        if suffix.len() > total_len {
            return false;
        }
        let suffix_start = total_len - suffix.len();
        for (offset, &byte) in suffix.iter().enumerate() {
            let position = suffix_start + offset;
            // A constant position must hold its template byte; a variable one, an alphabet byte.
            let byte_allowed = if ((self.constant_mask >> position) & 1) != 0 {
                self.template_bytes[position] == byte
            } else {
                alphabet.inverse[usize::from(byte)] != NO_DIGIT
            };
            if !byte_allowed {
                return false;
            }
        }
        true
    }

    /// True iff `byte` (or its opposite ASCII case) appears as one of this skeleton's constant
    /// delimiter bytes.
    #[inline]
    #[must_use]
    pub(crate) fn has_constant_byte_ignore_ascii_case(&self, byte: u8) -> bool {
        let mut remaining_mask = self.constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            if self.template_bytes[position].eq_ignore_ascii_case(&byte) {
                return true;
            }
            remaining_mask &= remaining_mask - 1;
        }
        false
    }

    /// True iff `needle` can appear as a substring of any row matching this skeleton and
    /// `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn might_contain_substring(&self, needle: &[u8], alphabet: &Alphabet16) -> bool {
        needle.len() <= usize::from(self.total_len)
            && needle.iter().all(|&byte| {
                alphabet.inverse[usize::from(byte)] != NO_DIGIT || self.has_constant_byte(byte)
            })
    }

    /// True iff `needle` fits within this skeleton's row length and every byte matches `alphabet`
    /// or one of this skeleton's constant bytes (case-insensitively for ASCII).
    #[inline]
    #[must_use]
    pub(crate) fn covers_ignore_ascii_case(&self, needle: &[u8], alphabet: &Alphabet16) -> bool {
        needle.len() <= usize::from(self.total_len)
            && needle.iter().all(|&byte| {
                alphabet.contains_ignore_ascii_case(byte)
                    || self.has_constant_byte_ignore_ascii_case(byte)
            })
    }

    /// True iff `row` can match this skeleton's length, constant delimiters, and `alphabet`
    /// under ASCII case-insensitive comparison.
    #[inline]
    #[must_use]
    pub(crate) fn matches_row_ignore_ascii_case(&self, row: &[u8], alphabet: &Alphabet16) -> bool {
        if row.len() != usize::from(self.total_len) {
            return false;
        }
        let mut remaining_mask = self.constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            if !row[position].eq_ignore_ascii_case(&self.template_bytes[position]) {
                return false;
            }
            remaining_mask &= remaining_mask - 1;
        }
        self.variable_positions[..usize::from(self.variable_len)]
            .iter()
            .all(|&variable_position| {
                alphabet.contains_ignore_ascii_case(row[usize::from(variable_position)])
            })
    }

    /// True iff `prefix` can be an ASCII case-insensitive prefix of any row matching this
    /// skeleton and `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn matches_prefix_ignore_ascii_case(
        &self,
        prefix: &[u8],
        alphabet: &Alphabet16,
    ) -> bool {
        if prefix.len() > usize::from(self.total_len) {
            return false;
        }
        for (position, &byte) in prefix.iter().enumerate() {
            let byte_allowed = if ((self.constant_mask >> position) & 1) != 0 {
                self.template_bytes[position].eq_ignore_ascii_case(&byte)
            } else {
                alphabet.contains_ignore_ascii_case(byte)
            };
            if !byte_allowed {
                return false;
            }
        }
        true
    }

    /// True iff `suffix` can be an ASCII case-insensitive suffix of any row matching this
    /// skeleton and `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn matches_suffix_ignore_ascii_case(
        &self,
        suffix: &[u8],
        alphabet: &Alphabet16,
    ) -> bool {
        let total_len = usize::from(self.total_len);
        if suffix.len() > total_len {
            return false;
        }
        let suffix_start = total_len - suffix.len();
        for (offset, &byte) in suffix.iter().enumerate() {
            let position = suffix_start + offset;
            let byte_allowed = if ((self.constant_mask >> position) & 1) != 0 {
                self.template_bytes[position].eq_ignore_ascii_case(&byte)
            } else {
                alphabet.contains_ignore_ascii_case(byte)
            };
            if !byte_allowed {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;
    use crate::config::DECODE_BUFFER_PADDING;
    use crate::util::bytes::slice_contains;
    use crate::util::input::SliceRows;

    /// The exception length array `[1, 255]` packs with a 1-byte base, which a `[0, max]`
    /// range estimate misses; the pre-check must still agree with the encoder at every ceiling.
    #[test]
    fn radix64_ceiling_check_agrees_with_encoder_at_every_ceiling() {
        let body = vec![b'a'; 100];
        let short_exception = b"!".to_vec();
        let long_exception = vec![b'!'; 255];
        let mut owned = vec![short_exception, long_exception];
        owned.extend(std::iter::repeat_n(body, 40));
        let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let source = SliceRows::new(&rows, None).expect("valid rows");
        let total_raw_bytes: usize = rows.iter().map(|row| row.len()).sum();
        let mut mask = [0u64; 4];
        for byte in b'a'..=b'z' {
            mask[usize::from(byte >> 6)] |= 1 << (byte & 63);
        }
        let alphabet = Alphabet64::from_mask(mask);
        let sizes = |ceiling: usize| PforSizes {
            total_raw_bytes: narrow(total_raw_bytes),
            payload_estimate: 0,
            meta_bytes: narrow(Alphabet64::WIRE_LEN),
            ceiling_bytes: narrow(ceiling),
        };
        let encoded = |ceiling: usize| {
            encode_with_pfor_exceptions(&source, &sizes(ceiling), |row, sink| {
                alphabet.try_encode_row(row, sink)
            })
        };
        let RadixEncoded {
            payload,
            exceptions,
            ..
        } = encoded(usize::MAX).expect("within the exception budget");
        let exact =
            payload.len() - 32 + 64 + exceptions.map_or(0, |exception| exception.wire_len());
        for ceiling in exact - 3..=exact + 3 {
            assert_eq!(
                radix64_beats_ceiling(&source, &sizes(ceiling), &alphabet),
                encoded(ceiling).is_some(),
                "ceiling {ceiling}, exact wire {exact}"
            );
        }
    }

    #[test]
    fn nibble16_roundtrip_all_lengths() {
        let hex: Vec<&[u8]> = vec![
            b"0123456789abcdef0123456789abcdef",
            b"fedcba9876543210fedcba9876543210",
            b"deadbeefcafebabe0123456789abcdef",
            b"00112233445566778899aabbccddeeff",
        ];
        let sample = RadixSample::from_rows(hex.as_slice());
        let Some(Radix4Candidate::Nibble16 { alphabet, .. }) =
            Radix4Candidate::discover(&sample, &hex.as_slice())
        else {
            panic!("hex rows should discover uniform Nibble16");
        };

        let full =
            b"0123456789abcdefdeadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff";
        for len in 1..=full.len() {
            let source = &full[..len];
            let mut packed = Vec::new();
            alphabet.encode(source, &mut packed);
            assert!(alphabet.is_canonical(&packed, len, alphabet.digits()));
            for (char_index, &byte) in source.iter().enumerate() {
                assert_eq!(alphabet.byte_at(&packed, char_index), byte);
            }
            packed.resize(packed.len() + 32, 0);
            let mut target = vec![0u8; len + DECODE_BUFFER_PADDING as usize];
            dispatch!(Level::new(), simd => {
                let registers = NibbleSimdRegisters::load(simd, &alphabet);
                decode_nibble16_simd(simd, &packed, len, registers, &mut target);
            });
            assert_eq!(&target[..len], source, "nibble16 mismatch at len={len}");
        }
    }

    /// Template bytes and constant mask for a `total_len`-byte skeleton row with `variable_len`
    /// variable bytes: constant delimiters are spread across the row (including chunk boundaries
    /// 15/16/32/48), and any still missing fill the last free positions.
    fn spread_constant_template(total_len: usize, variable_len: usize) -> ([u8; 64], u64) {
        let constant_count = total_len - variable_len;
        let mut template_bytes = [0u8; 64];
        let mut constant_mask = 0u64;
        let mut placed = 0usize;
        for (position, slot) in template_bytes.iter_mut().enumerate().take(total_len) {
            if placed < constant_count
                && (position % (total_len / constant_count.max(1)).max(1) == 0)
            {
                constant_mask |= 1u64 << position;
                *slot = b'-';
                placed += 1;
            }
        }
        for position in (0..total_len).rev() {
            if placed == constant_count {
                break;
            }
            if ((constant_mask >> position) & 1) == 0 {
                constant_mask |= 1u64 << position;
                template_bytes[position] = b':';
                placed += 1;
            }
        }
        (template_bytes, constant_mask)
    }

    #[test]
    fn skeleton_decode_row_simd_all_length_boundaries() {
        let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
        // Cover variable_len <= 30 (previously hit scalar fallback), exact fast-path ceiling
        // (variable_len == 32, total_len == 48), and general 64B scatter (> 32 variable / > 48
        // total).
        let shapes: &[(usize, usize)] = &[
            (16, 12),
            (24, 19),
            (32, 30),
            (36, 32),
            (48, 32),
            (48, 33),
            (49, 32),
            (54, 46),
            (64, 56),
            (64, 63),
        ];
        for &(total_len, variable_len) in shapes {
            let (template_bytes, constant_mask) = spread_constant_template(total_len, variable_len);
            let skeleton =
                SkeletonTemplate::from_parts(narrow(total_len), template_bytes, constant_mask);
            assert_eq!(usize::from(skeleton.variable_len), variable_len);

            let mut row = Vec::with_capacity(total_len);
            let mut variable_index = 0usize;
            for (position, &template_byte) in template_bytes.iter().enumerate().take(total_len) {
                if ((constant_mask >> position) & 1) != 0 {
                    row.push(template_byte);
                } else {
                    row.push(alphabet.digit_bytes[(variable_index * 7 + 3) % 16]);
                    variable_index += 1;
                }
            }
            assert!(skeleton.matches_row(&row, &alphabet));

            let mut packed = Vec::new();
            skeleton.encode(&row, &alphabet, &mut packed);
            packed.resize(packed.len() + 32, 0);

            // Both padded target (64B) and exact unpadded target (total_len) must decode bit-exact.
            let mut padded_target = [0xAAu8; 64];
            let mut exact_target = vec![0x55u8; total_len];
            dispatch!(Level::new(), simd => {
                let nibble_registers = NibbleSimdRegisters::load(simd, &alphabet);
                let skeleton_registers = SkeletonSimdRegisters::load(simd, &skeleton);
                assert_eq!(skeleton_registers.use_fast_path, variable_len <= 32 && total_len <= 48);
                skeleton.decode_row_simd(
                    simd,
                    &packed,
                    nibble_registers,
                    skeleton_registers,
                    &mut padded_target,
                );
                skeleton.decode_row_simd(
                    simd,
                    &packed,
                    nibble_registers,
                    skeleton_registers,
                    &mut exact_target,
                );
            });
            assert_eq!(
                &padded_target[..total_len],
                row.as_slice(),
                "padded mismatch for total_len={total_len}, variable_len={variable_len}"
            );
            assert_eq!(
                exact_target.as_slice(),
                row.as_slice(),
                "exact mismatch for total_len={total_len}, variable_len={variable_len}"
            );
        }
    }

    #[test]
    fn nibble16_compressed_contains_simd_all_lengths_and_boundaries() {
        let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
        // Deterministic non-repeating hex stream of length 140 (covers compressed.len() up to 70).
        let mut stream = Vec::with_capacity(140);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..140 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            stream.push(alphabet.digit_bytes[((state >> 60) as usize) & 0x0F]);
        }

        // Cover compressed.len() across <16, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 64, 65.
        let row_lengths = [
            15usize, 16, 31, 32, 33, 34, 35, 45, 46, 47, 48, 61, 62, 63, 64, 65, 66, 94, 95, 96,
            97, 98, 127, 128, 129, 130,
        ];
        for &row_len in &row_lengths {
            let row = &stream[..row_len];
            let mut packed = Vec::new();
            alphabet.encode(row, &mut packed);

            // Collect needles covering start, 16B compressed-chunk crossings (decoded ~30..34,
            // ~62..66, ~94..98), very tail bytes, and odd-length trailing-nibble traps (appending
            // digit_bytes[0] == b'0' after the last real byte).
            let mut needles: Vec<Vec<u8>> = vec![
                b"0".to_vec(),
                b"f".to_vec(),
                b"00".to_vec(),
                b"ff".to_vec(),
                b"dead".to_vec(),
                b"0123456".to_vec(),
                [row[row_len - 1], alphabet.digit_bytes[0]].to_vec(),
                [row[row_len - 2], row[row_len - 1], alphabet.digit_bytes[0]].to_vec(),
            ];
            for needle_len in [1usize, 2, 3, 4, 5, 7, 16] {
                if needle_len <= row_len {
                    for raw_offset in [
                        0usize,
                        1,
                        row_len / 2,
                        30,
                        31,
                        32,
                        62,
                        63,
                        row_len - needle_len,
                    ] {
                        let position = raw_offset.min(row_len - needle_len);
                        needles.push(row[position..position + needle_len].to_vec());
                    }
                }
            }

            dispatch!(Level::new(), simd => {
                for needle in &needles {
                    let pattern = NibbleNeedleSimd::prepare(simd, needle, &alphabet, true);
                    let got = nibble16_compressed_contains_simd(
                        simd,
                        &packed,
                        row_len,
                        needle,
                        &alphabet,
                        &pattern,
                    );
                    let want = slice_contains(row, needle);
                    assert_eq!(
                        got, want,
                        "nibble16_compressed_contains_simd mismatch at row_len={row_len} \
                         (comp={}) needle={:?}",
                        packed.len(),
                        std::str::from_utf8(needle)
                    );
                }
            });
        }
    }

    #[test]
    fn nibble16_compressed_contains_simd_adversarial_long_needles_even_and_odd() {
        let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");

        // Repetitive row that passes the 2-pair SIMD prefilter and triggers O(L*M) in naive code.
        let mut row = vec![b'0'; 4_000];
        row.extend_from_slice(b"01");
        let mut packed = Vec::new();
        alphabet.encode(&row, &mut packed);

        for needle_len in [4usize, 5, 63, 64, 65, 500, 501] {
            let mut miss_needle = vec![b'0'; needle_len - 1];
            miss_needle.push(b'2');
            dispatch!(Level::new(), simd => {
                let pattern = NibbleNeedleSimd::prepare(simd, &miss_needle, &alphabet, true);
                assert!(!nibble16_compressed_contains_simd(
                    simd,
                    &packed,
                    row.len(),
                    &miss_needle,
                    &alphabet,
                    &pattern,
                ));
            });

            for offset in [
                0usize,
                1,
                100,
                101,
                row.len() - needle_len - 1,
                row.len() - needle_len,
            ] {
                let mut hit_row = row.clone();
                let mut hit_needle = vec![b'0'; needle_len - 2];
                hit_needle.extend_from_slice(b"ab");
                hit_row[offset..offset + needle_len].copy_from_slice(&hit_needle);
                let mut hit_packed = Vec::new();
                alphabet.encode(&hit_row, &mut hit_packed);
                dispatch!(Level::new(), simd => {
                    let pattern = NibbleNeedleSimd::prepare(simd, &hit_needle, &alphabet, true);
                    assert!(
                        nibble16_compressed_contains_simd(
                            simd,
                            &hit_packed,
                            hit_row.len(),
                            &hit_needle,
                            &alphabet,
                            &pattern,
                        ),
                        "expected match at offset={offset} needle_len={needle_len}"
                    );
                });
            }
        }
    }

    #[test]
    fn radix64_roundtrip_all_lengths() {
        let base64_rows: Vec<&[u8]> = vec![
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            b"9876543210zyxwvutsrqponmlkjihgfedcbaZYXWVUTSRQPONMLKJIHGFEDCBA/+",
        ];
        let sample = RadixSample::from_rows(&base64_rows);
        let Some(candidate) = discover_radix64_sample(&sample) else {
            panic!("base64 rows should discover uniform Radix64");
        };
        let full =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/0123456789abcdef";
        for len in 1..=full.len() {
            let source = &full[..len];
            let mut packed = Vec::new();
            candidate.alphabet.encode(source, &mut packed);
            let compressed_len = packed.len();
            assert!(
                candidate
                    .alphabet
                    .is_canonical(&packed, len, candidate.alphabet.digits())
            );
            for (char_index, &byte) in source.iter().enumerate() {
                assert_eq!(candidate.alphabet.byte_at(&packed, char_index), byte);
            }
            packed.resize(compressed_len + 32, 0);
            let mut target = vec![0u8; len + DECODE_BUFFER_PADDING as usize];
            dispatch!(Level::new(), simd => {
                let registers = Radix64SimdRegisters::load(simd, &candidate.alphabet);
                decode_radix64_simd(
                    &packed,
                    0..compressed_len,
                    len,
                    registers,
                    &candidate.alphabet,
                    &mut target,
                );
            });
            assert_eq!(&target[..len], source, "radix64 mismatch at len={len}");
        }
    }

    #[test]
    fn skeleton_skip_wire_matches_read_wire_on_valid_and_invalid_inputs() {
        for &(total_len, variable_len) in &[(1usize, 1usize), (16, 12), (36, 32), (64, 56)] {
            let (template_bytes, constant_mask) = spread_constant_template(total_len, variable_len);
            let skeleton =
                SkeletonTemplate::from_parts(narrow(total_len), template_bytes, constant_mask);
            let mut wire = Vec::new();
            skeleton.write_wire(&mut wire);
            wire.push(0xAA);

            let (mut rc, mut sc) = (WireReader::new(&wire), WireReader::new(&wire));
            let decoded = SkeletonTemplate::read_wire(&mut rc).expect("read_wire");
            SkeletonTemplate::skip_wire(&mut sc).expect("skip_wire");
            assert_eq!(
                (decoded.total_len(), decoded.constant_mask(), sc.position()),
                (
                    skeleton.total_len(),
                    skeleton.constant_mask(),
                    rc.position()
                )
            );
            assert_eq!(sc.read_u8().expect("sentinel"), 0xAA);
            sc.finish().expect("no extra bytes");
        }

        // Invalid headers: len 0, len 65, mask bit past len, all-constant len 8 & 64.
        for (len, mask, extra) in [
            (0u8, 0u64, 0usize),
            (65, 0, 0),
            (8, 1u64 << 8, 1),
            (8, 0xFF, 8),
            (64, u64::MAX, 64),
        ] {
            let mut bad = vec![len];
            bad.extend_from_slice(&mask.to_le_bytes());
            bad.resize(bad.len() + extra, b'-');
            let re = SkeletonTemplate::read_wire(&mut WireReader::new(&bad)).expect_err("read");
            let se = SkeletonTemplate::skip_wire(&mut WireReader::new(&bad)).expect_err("skip");
            assert_eq!(re, se);
        }

        // Truncated header and truncated constant bytes.
        let (tb, cm) = spread_constant_template(36, 32);
        let mut full = Vec::new();
        SkeletonTemplate::from_parts(36, tb, cm).write_wire(&mut full);
        for t in [0, 1, 8, 9, full.len() - 1] {
            assert!(matches!(
                SkeletonTemplate::read_wire(&mut WireReader::new(&full[..t])),
                Err(FrseError::Truncated { .. })
            ));
            assert!(matches!(
                SkeletonTemplate::skip_wire(&mut WireReader::new(&full[..t])),
                Err(FrseError::Truncated { .. })
            ));
        }
    }

    #[test]
    fn skeleton_wire_rejects_invalid_mask() {
        let mut wire = vec![8u8];
        wire.extend_from_slice(&(1u64 << 10).to_le_bytes());
        wire.push(b'-');
        let mut reader = WireReader::new(&wire);
        assert!(matches!(
            SkeletonTemplate::read_wire(&mut reader),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn radix_exceptions_wire_roundtrip_and_rejects_unsorted() {
        let exceptions =
            RadixExceptions::new(vec![2, 17, 40], vec![0, 3, 3, 7], b"N/Anull".to_vec());
        let mut wire = Vec::new();
        exceptions.write_wire(&mut wire);
        assert_eq!(wire.len(), exceptions.wire_len());
        let mut reader = WireReader::new(&wire);
        let roundtrip = RadixExceptions::read_wire(&mut reader, 64).expect("valid exceptions");
        reader.finish().expect("no trailing bytes");
        assert_eq!(roundtrip.get(2), Some(&b"N/A"[..]));
        assert_eq!(roundtrip.get(17), Some(&b""[..]));
        assert_eq!(roundtrip.get(40), Some(&b"null"[..]));
        assert_eq!(roundtrip.get(3), None);

        // Unsorted row_ids must be rejected.
        // `new` leaves ordering to the encoder and reader, so this builds a table only the
        // reader rejects.
        let unsorted = RadixExceptions::new(vec![10, 5], vec![0, 1, 2], b"ab".to_vec());
        let mut bad_wire = Vec::new();
        unsorted.write_wire(&mut bad_wire);
        let mut bad_reader = WireReader::new(&bad_wire);
        assert!(matches!(
            RadixExceptions::read_wire(&mut bad_reader, 64),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    fn assert_pfor_matches(
        source: &SliceRows<'_>,
        meta_bytes: usize,
        matches_fn: impl Fn(&[u8]) -> bool,
        encode_fn: impl Fn(&[u8], &mut Vec<u8>),
        try_alloc: impl FnMut(&[u8], &mut encode::AllocatingPforSink) -> bool,
        try_count: impl FnMut(&[u8], &mut encode::CountingPforSink) -> bool,
    ) {
        use crate::config::RESIDUAL_PADDING_BYTES;
        use crate::util::input::RowSource;

        let (mut ref_off, mut ref_pay, mut exc_ids, mut exc_off, mut exc_data) =
            (Vec::new(), Vec::new(), Vec::new(), vec![0u32], Vec::new());
        let mut total_raw = 0usize;
        for i in 0..source.len() {
            ref_off.push(narrow(ref_pay.len()));
            let Some(row) = source.row_opt(i) else {
                continue;
            };
            total_raw += row.len();
            if matches_fn(row) {
                encode_fn(row, &mut ref_pay);
            } else {
                exc_ids.push(narrow(i));
                exc_data.extend_from_slice(row);
                exc_off.push(narrow(exc_data.len()));
            }
        }
        ref_off.push(narrow(ref_pay.len()));
        let sizes = PforSizes {
            total_raw_bytes: narrow(total_raw),
            payload_estimate: 0,
            meta_bytes: narrow(meta_bytes),
            ceiling_bytes: u64::MAX,
        };
        let enc = encode_with_pfor_exceptions(source, &sizes, try_alloc).expect("pfor");
        let cnt = count_with_pfor_exceptions(source, &sizes, try_count).expect("count");
        let exc = enc.exceptions.as_deref().expect("exceptions");
        assert_eq!(enc.byte_offsets, ref_off);
        assert_eq!(
            &enc.payload[..enc.payload.len() - RESIDUAL_PADDING_BYTES],
            ref_pay.as_slice()
        );
        assert_eq!(
            (
                exc.row_ids(),
                exc.byte_offsets.as_slice(),
                exc.data.as_slice()
            ),
            (exc_ids.as_slice(), exc_off.as_slice(), exc_data.as_slice())
        );
        assert_eq!(
            (cnt.payload_bytes, cnt.exception_wire_bytes),
            (narrow(ref_pay.len()), narrow(exc.wire_len()))
        );
    }

    #[test]
    fn try_encode_row_pfor_rollback_matches_two_pass_reference() {
        // 1. Nibble16: odd/even clean, NULL, mid-row and final-byte exceptions.
        let hex = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
        let mut n16: Vec<&[u8]> = vec![b"0123456789abcdef0123456789abcdef"; 64];
        n16[1] = b"0123456789abcde";
        n16[2] = b"012345Z789";
        n16[5] = b"ignored_null!";
        n16[20] = b"0123456789abX";
        n16[40] = b"0123456789aYcd";
        let mut val = vec![0xFFu8; 8];
        val[0] &= !(1u8 << 5);
        let src = SliceRows::new(&n16, Some(&val)).expect("rows");
        assert_pfor_matches(
            &src,
            Alphabet16::WIRE_LEN,
            |r| hex.covers(r),
            |r, o| hex.encode(r, o),
            |r, s| hex.try_encode_row(r, s),
            |r, s| hex.try_encode_row(r, s),
        );

        // 2. SkeletonNibble16: wrong-len, bad-delimiter, mid-row and final variable-byte exceptions.
        let mut tpl = [0u8; 64];
        for i in [4, 9, 14] {
            tpl[i] = b'-';
        }
        let sk = SkeletonTemplate::from_parts(19, tpl, (1 << 4) | (1 << 9) | (1 << 14));
        let mut sk_rows: Vec<&[u8]> = vec![b"0123-4567-89ab-cdef"; 64];
        sk_rows[3] = b"0123-4567-89Zb-cdef";
        sk_rows[10] = b"0123_4567-89ab-cdef";
        sk_rows[25] = b"short";
        sk_rows[30] = b"0123-4567-89ab-cde!";
        let sk_src = SliceRows::new(&sk_rows, None).expect("rows");
        assert_pfor_matches(
            &sk_src,
            Alphabet16::WIRE_LEN + sk.wire_len(),
            |r| sk.matches_row(r, &hex),
            |r, o| sk.encode(r, &hex, o),
            |r, s| sk.try_encode_row(r, &hex, s),
            |r, s| sk.try_encode_row(r, &hex, s),
        );

        // 3. Radix64: mod 4 in 0..4, mid-chunk and remainder exceptions.
        let b64 = Alphabet64::from_digit_bytes(
            *b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
        );
        let mut r64: Vec<&[u8]> = vec![b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"; 64];
        r64[0] = b"ABCDE";
        r64[1] = b"ABCDEF";
        r64[2] = b"ABCDEFG";
        r64[4] = b"ABCDEFGH!IJK";
        r64[15] = b"ABCDEFGH@";
        r64[33] = b"ABCDEFGH#I";
        let r64_src = SliceRows::new(&r64, None).expect("rows");
        assert_pfor_matches(
            &r64_src,
            Alphabet64::WIRE_LEN,
            |r| b64.covers(r),
            |r, o| b64.encode(r, o),
            |r, s| b64.try_encode_row(r, s),
            |r, s| b64.try_encode_row(r, s),
        );
    }

    #[test]
    fn alphabets_is_canonical_tail_lengths_and_rejections() {
        let mut a16_b = [0u8; 16];
        a16_b[..10].copy_from_slice(b"0123456789");
        let a16 = Alphabet16::from_digit_bytes(a16_b);
        let d16 = a16.digits();
        assert_eq!(d16, 11);
        for len in 0..=9usize {
            let inp: Vec<u8> = (0..len).map(|i| b'0' + narrow::<u8, _>(i % 10)).collect();
            let mut pk = Vec::new();
            a16.encode(&inp, &mut pk);
            assert!(a16.is_canonical(&pk, len, d16) && a16.is_canonical(&pk, len, 16));
            if len % 2 == 1 {
                let mut bad = pk.clone();
                *bad.last_mut().expect("non-empty") |= 0x10;
                assert!(!a16.is_canonical(&bad, len, d16) && !a16.is_canonical(&bad, len, 16));
            }
            for pos in 0..len {
                let mut bad = pk.clone();
                let s = (pos & 1) * 4;
                bad[pos >> 1] = (bad[pos >> 1] & !(0x0F << s)) | (narrow::<u8, _>(d16) << s);
                assert!(!a16.is_canonical(&bad, len, d16));
            }
        }

        let mut a64_b = [0u8; 64];
        a64_b[..36].copy_from_slice(b"0123456789abcdefghijklmnopqrstuvwxyz");
        let a64 = Alphabet64::from_digit_bytes(a64_b);
        let d64 = a64.digits();
        assert_eq!(d64, 37);
        let pack64 = |digits: &[u8]| -> Vec<u8> {
            let mut out = vec![0u8; (digits.len() * 6).div_ceil(8)];
            for (i, &d) in digits.iter().enumerate() {
                let (b, s) = ((i * 6) >> 3, (i * 6) & 7);
                out[b] |= d << s;
                if s > 2 {
                    out[b + 1] |= d >> (8 - s);
                }
            }
            out
        };
        for len in 0..=9usize {
            let digits: Vec<u8> = (0..len).map(|i| narrow::<u8, _>((i * 7) % d64)).collect();
            let pk = pack64(&digits);
            assert!(a64.is_canonical(&pk, len, d64) && a64.is_canonical(&pk, len, 64));
            let tail_bits = (len * 6) & 7;
            if tail_bits != 0 {
                let mut bad = pk.clone();
                *bad.last_mut().expect("non-empty") |= 1u8 << tail_bits;
                assert!(!a64.is_canonical(&bad, len, d64) && !a64.is_canonical(&bad, len, 64));
            }
            for pos in 0..len {
                let mut bad = digits.clone();
                bad[pos] = narrow::<u8, _>(d64);
                assert!(!a64.is_canonical(&pack64(&bad), len, d64));
            }
        }
    }

    #[test]
    fn radix_exceptions_rejects_constant_run_bomb_without_oom() {
        // Forge `exception_count = u32::MAX` encoded as a tiny all-zero constant run:
        // must fail immediately on group 0 without allocating 16 GiB.
        let huge_count = u32::MAX as usize;
        let mut wire = Vec::new();
        wire.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut body = Vec::new();
        // `CONSTANT_RUN_BIT_WIDTH_TAG` (62), `extra_groups` varint for `ceil(u32::MAX / 64) - 2`,
        // `value_min = 0`.
        body.push(62u8);
        let extra_groups = huge_count.div_ceil(64) - 2;
        let mut v: u32 = narrow(extra_groups);
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            body.push(b);
            if v == 0 {
                break;
            }
        }
        body.push(0u8);
        wire.extend_from_slice(&narrow::<u32, _>(body.len()).to_le_bytes());
        wire.extend_from_slice(&body);
        assert!(matches!(
            RadixExceptions::read_wire(&mut WireReader::new(&wire), huge_count),
            Err(FrseError::CorruptBlock { .. })
        ));
    }
}
