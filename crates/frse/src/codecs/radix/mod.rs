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
    NibbleSimdRegisters, Radix64SimdRegisters, RadixSimdRegisters, SkeletonSimdRegisters,
    decode_nibble16_simd, decode_radix64_simd,
};
pub(crate) use encode::{
    PforSizes, Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample,
    discover_radix64_sample, encode_with_pfor_exceptions, radix64_beats_ceiling,
    refine_radix64_alphabet,
};
pub(crate) use query::{NibbleNeedleSimd, nibble16_compressed_contains_simd};

use crate::errors::CodecError;
use crate::util::bitmap::{BYTE_BIT_MASK, BYTE_SHIFT};
use crate::util::bytes::mask_popcount;
use crate::util::wire::{
    CountingSink, WireReader, WireSink, read_packed_u32_lens, read_packed_u32_slice,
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

    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.extend_bytes(&self.digit_bytes);
    }

    /// Validate and borrow the canonical leading slice of distinct alphabet bytes directly from
    /// `reader` with zero heap allocation.
    pub(crate) fn read_wire_borrowed<'a>(
        reader: &mut WireReader<'a>,
    ) -> Result<&'a [u8], CodecError> {
        let raw = reader.read_bytes(N)?;
        let mut seen = [false; 256];
        let mut digits = 0usize;
        while digits < N && !seen[usize::from(raw[digits])] {
            seen[usize::from(raw[digits])] = true;
            digits += 1;
        }
        assert!(digits >= 1, "the first digit byte is never a duplicate");
        if raw[digits..].iter().any(|&byte| byte != 0) {
            return Err(CodecError::CorruptBlock {
                detail: "alphabet has non-zero entries after first duplicate",
            });
        }
        Ok(&raw[..digits])
    }

    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        let digit_bytes = reader.read_array::<N>()?;
        let mut seen = [false; 256];
        let mut digits = 0usize;
        while digits < N && !seen[usize::from(digit_bytes[digits])] {
            seen[usize::from(digit_bytes[digits])] = true;
            digits += 1;
        }
        assert!(digits >= 1, "the first digit byte is never a duplicate");
        if digit_bytes[digits..].iter().any(|&byte| byte != 0) {
            return Err(CodecError::CorruptBlock {
                detail: "alphabet has non-zero entries after first duplicate",
            });
        }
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
        // Odd length: byte `decoded_len / 2` (floor) holds the last nibble and must pad with 0.
        if decoded_len % 2 == 1
            && compressed
                .get(decoded_len / 2)
                .is_some_and(|&byte| byte >> 4 != 0)
        {
            return false;
        }
        digits >= 16
            || (0..decoded_len).all(|char_index| {
                usize::from(
                    (compressed[char_index >> 1] >> ((char_index & 1) * 4)) & NIBBLE_DIGIT_MASK,
                ) < digits
            })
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
        let tail_bits = (decoded_len * 6) & BYTE_BIT_MASK;
        if tail_bits != 0
            && compressed
                .last()
                .is_some_and(|&byte| byte >> tail_bits != 0)
        {
            return false;
        }
        digits >= 64
            || (0..decoded_len).all(|char_index| {
                let bit_offset = char_index * 6;
                let byte_index = bit_offset >> BYTE_SHIFT;
                let shift = bit_offset & BYTE_BIT_MASK;
                let low = u16::from(compressed[byte_index]);
                // As in `byte_at`: the 0 only fills bits the `& 0x3F` mask discards.
                let high = u16::from(compressed.get(byte_index + 1).copied().unwrap_or(0));
                usize::from(((low | (high << 8)) >> shift) & 0x3F) < digits
            })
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
    ) -> Result<Self, CodecError> {
        let exception_count = reader.read_u32_le()? as usize;
        if !(1..=row_count).contains(&exception_count) {
            return Err(CodecError::CorruptBlock {
                detail: "radix exception count must be in 1..=num_rows",
            });
        }
        let row_ids = read_packed_u32_slice(reader, exception_count)?;
        if row_ids.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(CodecError::CorruptBlock {
                detail: "radix exception row_ids must be strictly ascending",
            });
        }
        // Strictly ascending, so the last id bounds every other.
        if row_ids[exception_count - 1] as usize >= row_count {
            return Err(CodecError::CorruptBlock {
                detail: "radix exception row_id out of bounds",
            });
        }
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

    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        let total_len = reader.read_u8()?;
        if !(1..=64).contains(&total_len) {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton template total_len out of 1..=64 range",
            });
        }
        let constant_mask = reader.read_u64_le()?;
        if total_len < 64 && (constant_mask >> u32::from(total_len)) != 0 {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton const_mask sets bits past total_len",
            });
        }
        if constant_mask.count_ones() == u32::from(total_len) {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton template has zero variable positions",
            });
        }
        let mut template_bytes = [0u8; 64];
        let mut remaining_mask = constant_mask;
        while remaining_mask != 0 {
            let position = remaining_mask.trailing_zeros() as usize;
            template_bytes[position] = reader.read_u8()?;
            remaining_mask &= remaining_mask - 1;
        }
        Ok(Self::from_parts(total_len, template_bytes, constant_mask))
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
                alphabet.inverse[usize::from(row[usize::from(variable_position)])] != 255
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
                alphabet.inverse[usize::from(byte)] != 255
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
                alphabet.inverse[usize::from(byte)] != 255 || self.has_constant_byte(byte)
            })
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
            encode_with_pfor_exceptions(
                &source,
                &sizes(ceiling),
                |row| alphabet.covers(row),
                |row, out| alphabet.encode(row, out),
            )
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
        let Some(Radix4Candidate::Nibble16 { alphabet }) =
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
                        pattern,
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
    fn skeleton_wire_rejects_invalid_mask() {
        let mut wire = vec![8u8];
        wire.extend_from_slice(&(1u64 << 10).to_le_bytes());
        wire.push(b'-');
        let mut reader = WireReader::new(&wire);
        assert!(matches!(
            SkeletonTemplate::read_wire(&mut reader),
            Err(CodecError::CorruptBlock { .. })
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
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
