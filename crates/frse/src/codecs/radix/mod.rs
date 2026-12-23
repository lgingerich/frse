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
    NibbleSimdRegisters, Radix64SimdRegisters, Radix64Unpack, SkeletonSimdRegisters,
    decode_nibble16_scalar, decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
pub(crate) use encode::{
    DirectPforSink, NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN, PforCounted, PforSizes,
    RADIX64_DISTINCT_BYTES_MAX, Radix4Candidate, Radix64Candidate, RadixSample, RadixTelemetry,
    count_with_pfor_exceptions, discover_radix64_sample, encode_with_pfor_exceptions_into,
    radix_entropy_stats, refine_radix64_alphabet, skeleton_entropy_stats,
};
#[cfg(test)]
pub(crate) use encode::{RADIX64_ENTROPY_BIGRAMS_MIN, RADIX64_ENTROPY_BPC_MIN};
#[cfg(test)]
use encode::{RadixEncoded, encode_with_pfor_exceptions};
pub(crate) use query::{
    NibbleNeedleSimd, Radix64NeedleSimd, RadixByteProbe, SkeletonContainsPlan, eval_prefix_between,
    eval_prefix_eq_ci, eval_prefix_starts_with, eval_suffix_ends_with,
    nibble16_compressed_contains_simd,
};

use crate::errors::FrseError;
use crate::util::bitmap::{BYTE_BIT_MASK, BYTE_SHIFT};
use crate::util::bytes::mask_popcount;
use crate::util::indexed_packed::{
    IndexedPackedU32, write_indexed_packed, write_indexed_packed_u32_lens,
};
use crate::util::wire::{CountingSink, PACKED_GROUP_SIZE, PackedValues, WireReader, WireSink};
use crate::util::{narrow, u64_to_usize};

/// `inverse` entry for a byte outside the alphabet (every real digit is below 64).
pub(crate) const NO_DIGIT: u8 = u8::MAX;

/// Trailing zero-byte pad appended to non-empty Radix packed payloads so every SIMD load
/// (`Nibble16`/`SkeletonNibble16` 16 B, `Radix64` 28 B) is unconditionally in-bounds without
/// per-row tail copies.
pub(crate) const RADIX_WIRE_TAIL_PAD: usize = 32;

/// Mask of one 4-bit `Nibble16` / `SkeletonNibble16` digit. Digits pack low nibble first, so
/// `packed_byte & NIBBLE_DIGIT_MASK` is the first of the two digits a byte holds.
pub(super) const NIBBLE_DIGIT_MASK: u8 = 0x0F;
/// Mask of one 6-bit `Radix64` digit. Digits pack least significant bits first, so
/// `packed_byte & RADIX64_DIGIT_MASK` is the first digit of a packed group.
pub(super) const RADIX64_DIGIT_MASK: u8 = 0x3F;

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

    /// True iff every byte in this alphabet is ASCII (`<= 0x7F`).
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.digit_bytes.is_ascii()
    }

    /// Digit-index -> decoded byte lookup table.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn digit_bytes(&self) -> &[u8; N] {
        &self.digit_bytes
    }

    /// Byte -> digit index ([`NO_DIGIT`] when the byte is not in the alphabet).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn inverse(&self) -> &[u8; 256] {
        &self.inverse
    }

    /// If every byte in `slice` has a unique case-equivalent byte in this alphabet (e.g. lowercase
    /// hex `0-9a-f` or uppercase Base32 `0-9A-Z`), write the exact-case folded bytes into `out`
    /// and return `true`. Returns `false` if any byte is absent in both cases or if an ASCII
    /// letter appears in both cases in this alphabet.
    #[inline]
    pub(crate) fn try_fold_ascii_ci(&self, slice: &[u8], out: &mut Vec<u8>) -> bool {
        out.clear();
        out.reserve(slice.len());
        for &byte in slice {
            if byte.is_ascii_alphabetic() {
                let lo = byte.to_ascii_lowercase();
                let hi = byte.to_ascii_uppercase();
                let has_lo = self.inverse[usize::from(lo)] != NO_DIGIT;
                let has_hi = self.inverse[usize::from(hi)] != NO_DIGIT;
                match (has_lo, has_hi) {
                    (true, false) => out.push(lo),
                    (false, true) => out.push(hi),
                    _ => return false,
                }
            } else if self.inverse[usize::from(byte)] != NO_DIGIT {
                out.push(byte);
            } else {
                return false;
            }
        }
        true
    }

    #[must_use]
    fn from_mask(mask: [u64; 4]) -> Self {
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

    /// True iff every byte in `slice` belongs to this alphabet.
    #[inline]
    #[must_use]
    pub(crate) fn covers(&self, slice: &[u8]) -> bool {
        slice
            .iter()
            .all(|&byte| self.inverse[usize::from(byte)] != NO_DIGIT)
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

    /// Smallest and largest byte value present in this canonical alphabet.
    #[inline]
    #[must_use]
    pub(crate) fn min_max_byte(&self) -> (u8, u8) {
        let mut lo = u8::MAX;
        let mut hi = 0u8;
        for &b in &self.digit_bytes[..self.digits()] {
            lo = lo.min(b);
            hi = hi.max(b);
        }
        (lo, hi)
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

    /// Bitmask of 4-bit digits (`0..16`) matching `byte` (exact or ASCII-CI).
    #[inline(always)]
    #[must_use]
    fn digit_mask_for_byte<const IGNORE_ASCII_CASE: bool>(&self, byte: u8) -> u16 {
        let mut mask = 0u16;
        let d = self.inverse[usize::from(byte)];
        if d != NO_DIGIT {
            mask |= 1u16 << d;
        }
        if IGNORE_ASCII_CASE && byte.is_ascii_alphabetic() {
            let alt = byte ^ 0x20;
            let d_alt = self.inverse[usize::from(alt)];
            if d_alt != NO_DIGIT {
                mask |= 1u16 << d_alt;
            }
        }
        mask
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

    /// Packed bytes holding the first `char_count` characters of a row.
    fn packed_len(char_count: usize) -> usize;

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
    fn packed_len(char_count: usize) -> usize {
        char_count.div_ceil(2)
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
    fn packed_len(char_count: usize) -> usize {
        (char_count * 6).div_ceil(8)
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
    #[cfg(test)]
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

    /// Approximate heap bytes retained by this exception table's backing `Vec`s.
    #[inline]
    #[must_use]
    pub(crate) fn approx_heap_bytes(&self) -> usize {
        self.row_ids.capacity() * size_of::<u32>()
            + self.byte_offsets.capacity() * size_of::<u32>()
            + self.data.capacity()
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

    /// 64-bit mask of exception lanes in 64-row group `group_index`, computed with an `O(1)`
    /// range guard and at most one binary search per group (instead of 64 per-row searches).
    #[inline]
    #[must_use]
    pub(crate) fn group_mask(&self, group_index: usize) -> u64 {
        let start_row = narrow::<u32, _>(group_index * crate::util::wire::PACKED_GROUP_SIZE);
        let end_row = start_row.saturating_add(64);
        let last = self.row_ids[self.row_ids.len() - 1];
        if start_row > last || end_row <= self.row_ids[0] {
            return 0;
        }
        let mut idx = self.row_ids.partition_point(|&r| r < start_row);
        let mut mask = 0u64;
        while idx < self.row_ids.len() && self.row_ids[idx] < end_row {
            mask |= 1u64 << (self.row_ids[idx] - start_row);
            idx += 1;
        }
        mask
    }

    #[inline]
    pub(crate) fn iter_range(
        &self,
        start_row: u32,
        end_row: u32,
    ) -> impl Iterator<Item = (usize, &[u8])> + '_ {
        let lo = if start_row == 0 {
            0
        } else {
            self.row_ids.partition_point(|&r| r < start_row)
        };
        let hi = self.row_ids[lo..].partition_point(|&r| r < end_row) + lo;
        self.row_ids[lo..hi]
            .iter()
            .enumerate()
            .map(move |(offset, &row_id)| {
                let idx = lo + offset;
                let start = self.byte_offsets[idx] as usize;
                let end = self.byte_offsets[idx + 1] as usize;
                (row_id as usize, &self.data[start..end])
            })
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn wire_len(&self) -> usize {
        Self::wire_len_of(&self.row_ids, &self.byte_offsets, self.data.len())
    }

    /// Exact [`Self::write_wire`] size of an exception table with these row ids, data offsets,
    /// and `data_len` data bytes, without building the table.
    fn wire_len_of(row_ids: &[u32], byte_offsets: &[u32], data_len: usize) -> usize {
        let mut wire = Vec::new();
        Self::write_wire_parts(row_ids, byte_offsets, &mut wire);
        wire.len() + data_len
    }

    /// True iff every byte across all exception rows is ASCII (`<= 0x7F`).
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.data.is_ascii()
    }

    pub(crate) fn write_wire(&self, out: &mut Vec<u8>) {
        Self::write_wire_parts(&self.row_ids, &self.byte_offsets, out);
        out.extend_from_slice(&self.data);
    }

    /// Everything [`Self::write_wire`] writes except the trailing data bytes.
    fn write_wire_parts(row_ids: &[u32], byte_offsets: &[u32], out: &mut Vec<u8>) {
        assert!(
            !row_ids.is_empty(),
            "an exception table is written only when some row is an exception"
        );
        assert_eq!(
            byte_offsets.len(),
            row_ids.len() + 1,
            "one data offset per exception row plus the end"
        );
        out.extend_from_slice(&narrow::<u32, _>(row_ids.len()).to_le_bytes());
        write_len_prefixed_indexed(out, |buf| {
            write_indexed_packed(&PackedRowIdGaps(row_ids), buf);
        });
        write_len_prefixed_indexed(out, |buf| {
            write_indexed_packed_u32_lens(byte_offsets, buf);
        });
    }

    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        row_count: usize,
    ) -> Result<Self, FrseError> {
        let exception_count_u32 = reader.read_u32_le()?;
        let exception_count = exception_count_u32 as usize;
        if !(1..=row_count).contains(&exception_count) {
            return Err(FrseError::CorruptBlock {
                detail: "radix exception count must be in 1..=num_rows",
            });
        }
        let ids_wire_len = reader.read_u32_le()? as usize;
        let ids_wire = reader.read_bytes(ids_wire_len)?;
        let max_gap_sum =
            u32::try_from(row_count - exception_count).map_err(|_| FrseError::CorruptBlock {
                detail: "radix exception row_id out of bounds",
            })?;
        let (ids_view, _) = IndexedPackedU32::validate(ids_wire, exception_count_u32, max_gap_sum)?;

        let lens_wire_len = reader.read_u32_le()? as usize;
        let lens_wire = reader.read_bytes(lens_wire_len)?;
        let max_data_bytes =
            u32::try_from(reader.remaining().min(u32::MAX as usize)).expect("clamped to u32::MAX");
        let (lens_view, total_bytes_u32) =
            IndexedPackedU32::validate(lens_wire, exception_count_u32, max_data_bytes)?;
        let total_bytes = total_bytes_u32 as usize;
        // Every exception entry is non-empty (>= 1 byte), so checking `total_bytes >= exception_count`
        // before reading `data` bounds `exception_count <= reader.remaining()` and prevents OOM.
        if total_bytes < exception_count {
            return Err(FrseError::CorruptBlock {
                detail: "radix exception entry cannot be empty",
            });
        }
        let data = reader.read_bytes(total_bytes)?.to_vec();

        let mut row_ids = Vec::with_capacity(exception_count);
        let mut group_buf = [0u32; PACKED_GROUP_SIZE];
        let mut next_row_id = 0u32;
        for group_index in 0..ids_view.group_count() {
            let group_len = ids_view.unpack_group(group_index, &mut group_buf);
            for &gap in &group_buf[..group_len] {
                let row_id = next_row_id + gap;
                row_ids.push(row_id);
                next_row_id = row_id.wrapping_add(1);
            }
        }

        let mut byte_offsets = Vec::with_capacity(exception_count + 1);
        byte_offsets.push(0u32);
        let mut offset = 0u32;
        for group_index in 0..lens_view.group_count() {
            let group_len = lens_view.unpack_group(group_index, &mut group_buf);
            for &entry_len in &group_buf[..group_len] {
                if entry_len == 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "radix exception entry cannot be empty",
                    });
                }
                offset += entry_len;
                byte_offsets.push(offset);
            }
        }
        Ok(Self::new(row_ids, byte_offsets, data))
    }
}

/// Strictly ascending row IDs represented as non-negative gaps: `gaps[0] = row_ids[0]`,
/// `gaps[i] = row_ids[i] - row_ids[i - 1] - 1`. Sum is `<= row_count - len` (fits in `u32`).
struct PackedRowIdGaps<'a>(&'a [u32]);

impl PackedValues for PackedRowIdGaps<'_> {
    #[inline]
    fn count(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn group<'s>(
        &'s self,
        range: std::ops::Range<usize>,
        scratch: &'s mut [u32; PACKED_GROUP_SIZE],
    ) -> &'s [u32] {
        let out = &mut scratch[..range.len()];
        let mut prev = range.start.checked_sub(1).map(|i| self.0[i]);
        for (slot, &row_id) in out.iter_mut().zip(&self.0[range]) {
            *slot = match prev {
                None => row_id,
                Some(p) => {
                    assert!(
                        row_id > p,
                        "radix exception row_ids must be strictly ascending"
                    );
                    row_id - p - 1
                }
            };
            prev = Some(row_id);
        }
        out
    }
}

fn write_len_prefixed_indexed(out: &mut Vec<u8>, write: impl FnOnce(&mut Vec<u8>)) {
    let len_pos = out.len();
    out.extend_from_slice(&[0u8; 4]);
    write(out);
    let payload_len =
        u32::try_from(out.len() - len_pos - 4).expect("radix exception index payload fits in u32");
    out[len_pos..len_pos + 4].copy_from_slice(&payload_len.to_le_bytes());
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

    /// One bit per row byte that is a constant delimiter.
    #[cfg(test)]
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

    /// Constant template bytes for `0..total_len` (only positions with `is_constant_pos(pos)` are
    /// meaningful).
    #[inline(always)]
    #[must_use]
    pub(crate) fn template_bytes(&self) -> &[u8] {
        &self.template_bytes[..usize::from(self.total_len)]
    }

    /// True iff byte position `pos` (`< total_len`) is a constant template byte.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_constant_pos(&self, pos: usize) -> bool {
        ((self.constant_mask >> pos) & 1) != 0
    }

    /// Decoded byte position (`0..total_len`) of variable nibble `var_idx` (`< variable_len`).
    #[inline(always)]
    #[must_use]
    const fn var_pos(&self, var_idx: usize) -> usize {
        self.variable_positions[var_idx] as usize
    }

    /// Variable nibble index (`0..variable_len`) at decoded byte position `pos`, or `None` if
    /// `pos` is a constant template byte.
    #[inline(always)]
    #[must_use]
    const fn var_index_at(&self, pos: usize) -> Option<usize> {
        let src = self.output_source_indices[pos >> 4][pos & 15];
        if src == 64 { None } else { Some(src as usize) }
    }

    /// Decode a single byte at logical position `pos` (`< total_len`) in `O(1)` without decoding
    /// the full skeleton row.
    #[inline(always)]
    #[must_use]
    pub(crate) fn byte_at(&self, packed: &[u8], alphabet: &Alphabet16, pos: usize) -> u8 {
        let src = self.output_source_indices[pos >> 4][pos & 15];
        if src == 64 {
            self.template_bytes[pos]
        } else {
            alphabet.byte_at(packed, usize::from(src))
        }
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

    /// Exact `(min, max)` bounds on byte 0 of any row matching this skeleton template.
    #[inline]
    #[must_use]
    pub(crate) fn first_byte_bounds(&self, alphabet: &Alphabet16) -> Option<(u8, u8)> {
        if self.total_len == 0 {
            return None;
        }
        if (self.constant_mask & 1) != 0 {
            let b = self.template_bytes[0];
            Some((b, b))
        } else {
            Some(alphabet.min_max_byte())
        }
    }

    /// True iff `byte` matches one of this skeleton's constant delimiter bytes (exact or ASCII-CI).
    #[inline]
    #[must_use]
    pub(crate) fn has_constant_byte_case<const IGNORE_ASCII_CASE: bool>(&self, byte: u8) -> bool {
        let mut remaining_mask = self.constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            let tb = self.template_bytes[position];
            let matched = if IGNORE_ASCII_CASE {
                tb.eq_ignore_ascii_case(&byte)
            } else {
                tb == byte
            };
            if matched {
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

    /// True iff `needle` can appear as a substring of any row matching this skeleton and
    /// `alphabet`.
    #[inline]
    #[must_use]
    pub(crate) fn might_contain_substring(&self, needle: &[u8], alphabet: &Alphabet16) -> bool {
        needle.len() <= usize::from(self.total_len)
            && needle.iter().all(|&byte| {
                alphabet.inverse[usize::from(byte)] != NO_DIGIT
                    || self.has_constant_byte_case::<false>(byte)
            })
    }
}

#[cfg(test)]
mod tests;
