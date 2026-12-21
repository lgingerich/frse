//! Canonical 12-bit length-limited Huffman coding (`SymbolWidth::Huff12`) over the `SymbolTable`
//! phrase dictionary.
//!
//! - **Exact length-limited construction:** Package-Merge (`L_max = 12`) yields optimal bit lengths
//!   with `sum_{L > 0} 2^(12 - L) == 4096` for any alphabet of `2..=4096` active symbols.
//! - **8 KiB L1d decode LUT:** `lut[4096]: u16` packs `(sym << 4) | code_len` using LSB-first
//!   bit-reversed canonical codes, allowing 4 tokens per single `u64` load (`4 * 12 = 48 <= 57`
//!   bits available after `bit_pos & 7` shift) and `O(1)` first-token lookup (`tok0`) for
//!   compressed-domain predicate pushdown.
//! - **Wire format:** `total_symbols.div_ceil(2)` bytes of packed 4-bit code lengths (`0` = unused,
//!   `1..=12` = bits; low nibble = even symbol, high nibble = odd symbol; trailing high nibble must
//!   be `0` when `total_symbols` is odd).

use super::SYMBOLS_MAX;
use super::decode::read_u12_token;
use crate::errors::FrseError;
use crate::util::wire::{WireReader, WireSink};
use crate::util::{narrow, u64_to_usize};

/// Maximum Huffman code length in bits (`12` -> `4096`-entry `u16` LUT = `8 KiB` in L1d).
pub(crate) const HUFF12_MAX_BITS: u8 = 12;

/// Complete Kraft sum (`2^12 = 4096`) required for a canonical `Huff12` tree.
const HUFF12_KRAFT_SUM: u32 = 1u32 << HUFF12_MAX_BITS;

/// Number of entries in the `Huff12` direct-lookup decode table (`2^12 = 4096`).
pub(crate) const HUFF12_LUT_LEN: usize = 1 << HUFF12_MAX_BITS;

/// Bitmask extracting the low 12 bits of a loaded bitstream word.
pub(crate) const HUFF12_LUT_MASK: usize = HUFF12_LUT_LEN - 1;

const _: () = assert!(HUFF12_LUT_LEN == SYMBOLS_MAX);
const _: () = assert!((SYMBOLS_MAX - 1) <= 0x0FFF);
const _: () = assert!(HUFF12_MAX_BITS <= 0x0F);

/// Canonical 12-bit Huffman decode LUT and optional encode codewords attached to a `SymbolTable`
/// when `width == SymbolWidth::Huff12`.
#[derive(Debug, Clone)]
pub(crate) struct Huff12Tables {
    /// Packed `4096`-entry decode LUT (`8 KiB`): `entry = (sym << 4) | code_len` (`sym: 0..4096`,
    /// `code_len: 1..=12`). Complete (`kraft_sum == 4096`), so every 12-bit index is valid.
    lut: Box<[u16; HUFF12_LUT_LEN]>,
    /// Per-symbol bit lengths (`0` = unused, `1..=12` = Huffman code length), length =
    /// `total_symbols`.
    code_lens: Vec<u8>,
    /// Per-symbol LSB-first bit-reversed canonical code (`0..(1 << len)`). Populated during
    /// encoding and empty on wire-loaded read-only tables.
    enc_codes: Vec<u16>,
}

impl Huff12Tables {
    /// Exact serialized byte length of the packed 4-bit code-length array for `total_symbols`.
    #[inline]
    #[must_use]
    pub(crate) const fn wire_len(total_symbols: usize) -> usize {
        total_symbols.div_ceil(2)
    }

    /// Build canonical `Huff12Tables` from validated per-symbol bit lengths (`0..=12`).
    ///
    /// Rejects tables with fewer than 2 active symbols, any length `> 12`, or a non-complete Kraft
    /// sum (`sum 2^(12 - L) != 4096`).
    pub(crate) fn from_code_lens(code_lens: Vec<u8>, build_enc: bool) -> Result<Self, FrseError> {
        if code_lens.len() > SYMBOLS_MAX {
            return Err(FrseError::CorruptBlock {
                detail: "Huff12 code length table exceeds SYMBOLS_MAX",
            });
        }
        let mut bl_count = [0u32; (HUFF12_MAX_BITS as usize) + 1];
        let mut used_count = 0usize;
        let mut kraft_sum = 0u32;
        for &len in &code_lens {
            if len == 0 {
                continue;
            }
            if len > HUFF12_MAX_BITS {
                return Err(FrseError::CorruptBlock {
                    detail: "Huff12 code length exceeds 12 bits",
                });
            }
            bl_count[usize::from(len)] += 1;
            used_count += 1;
            kraft_sum += 1u32 << (HUFF12_MAX_BITS - len);
        }
        if used_count < 2 || kraft_sum != HUFF12_KRAFT_SUM {
            return Err(FrseError::CorruptBlock {
                detail: "Huff12 code lengths do not form a complete canonical prefix code",
            });
        }

        let mut next_code = [0u32; (HUFF12_MAX_BITS as usize) + 1];
        let mut code = 0u32;
        for bits in 1..=(HUFF12_MAX_BITS as usize) {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut lut = Box::new([0u16; HUFF12_LUT_LEN]);
        let mut enc_codes = if build_enc {
            vec![0u16; code_lens.len()]
        } else {
            Vec::new()
        };

        for (sym, &len_u8) in code_lens.iter().enumerate() {
            if len_u8 == 0 {
                continue;
            }
            let len = usize::from(len_u8);
            let msb_code: u16 = narrow(next_code[len]);
            next_code[len] += 1;
            let rev = msb_code.reverse_bits() >> (16 - len);
            if build_enc {
                enc_codes[sym] = rev;
            }
            let entry: u16 = (narrow::<u16, _>(sym) << 4) | u16::from(len_u8);
            let step = 1usize << len;
            let mut idx = usize::from(rev);
            while idx < HUFF12_LUT_LEN {
                lut[idx] = entry;
                idx += step;
            }
        }

        Ok(Self {
            lut,
            code_lens,
            enc_codes,
        })
    }

    /// Serialize the packed 4-bit code lengths into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        let total = self.code_lens.len();
        if out.is_counting() {
            out.skip_bytes(Self::wire_len(total));
            return;
        }
        let mut i = 0usize;
        while i + 1 < total {
            let lo = self.code_lens[i];
            let hi = self.code_lens[i + 1];
            out.push_byte((hi << 4) | lo);
            i += 2;
        }
        if i < total {
            out.push_byte(self.code_lens[i]);
        }
    }

    /// Read and validate packed 4-bit code lengths from `reader` and build the 8 KiB decode LUT.
    pub(crate) fn read_wire(
        reader: &mut WireReader<'_>,
        total_symbols: usize,
    ) -> Result<Self, FrseError> {
        let packed_len = Self::wire_len(total_symbols);
        let packed = reader.read_bytes(packed_len)?;
        let mut code_lens = Vec::with_capacity(total_symbols);
        let full_pairs = total_symbols / 2;
        for &byte in &packed[..full_pairs] {
            code_lens.push(byte & 0x0F);
            code_lens.push(byte >> 4);
        }
        if (total_symbols & 1) != 0 {
            let last = packed[full_pairs];
            if (last >> 4) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "non-zero trailing padding nibble in Huff12 code lengths",
                });
            }
            code_lens.push(last & 0x0F);
        }
        Self::from_code_lens(code_lens, false)
    }

    /// Direct 8 KiB decode LUT (`entry = (sym << 4) | code_len`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn lut(&self) -> &[u16; HUFF12_LUT_LEN] {
        &self.lut
    }

    /// Per-symbol bit lengths (`0` = unused, `1..=12` = bits).
    #[inline(always)]
    #[must_use]
    pub(crate) fn code_lens(&self) -> &[u8] {
        &self.code_lens
    }

    /// Decode one symbol at bit position `bit_pos` in `stream`, returning `(symbol, bit_len)`.
    ///
    /// Handles streams with fewer than 8 bytes remaining safely by zero-padding past `stream.len()`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn decode_one(&self, stream: &[u8], bit_pos: usize) -> (u16, usize) {
        let bits = peek_12_bits(stream, bit_pos);
        let entry = self.lut[bits];
        (entry >> 4, usize::from(entry & 0x0F))
    }

    /// `O(1)` first-token lookup at `bit_pos` in `stream` (for `tok0` predicate pushdown).
    #[inline(always)]
    #[must_use]
    pub(crate) fn peek_first_sym(&self, stream: &[u8], bit_pos: usize) -> u16 {
        self.lut[peek_12_bits(stream, bit_pos)] >> 4
    }

    /// Decode 4 consecutive `Huff12` tokens from one unaligned 8-byte LE load at `bit_pos`
    /// (`4 * 12 = 48 <= 57` bits, safe whenever `(bit_pos >> 3) + 8 <= payload.len()`).
    ///
    /// Returns `(masked_codes, bit_lens, total_bits_consumed)`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn decode_quad(
        lut: &[u16; HUFF12_LUT_LEN],
        mask: usize,
        payload: &[u8],
        bit_pos: usize,
    ) -> ([usize; 4], [usize; 4], usize) {
        let bp = bit_pos >> 3;
        let mut w = u64::from_le_bytes([
            payload[bp],
            payload[bp + 1],
            payload[bp + 2],
            payload[bp + 3],
            payload[bp + 4],
            payload[bp + 5],
            payload[bp + 6],
            payload[bp + 7],
        ]) >> (bit_pos & 7);
        let mut codes = [0usize; 4];
        let mut lens = [0usize; 4];
        let mut adv = 0usize;
        for k in 0..4 {
            let e = lut[u64_to_usize(w) & HUFF12_LUT_MASK];
            let l = usize::from(e & 0x0F);
            codes[k] = usize::from(e >> 4) & mask;
            lens[k] = l;
            w >>= l;
            adv += l;
        }
        (codes, lens, adv)
    }

    /// Append one symbol's canonical `Huff12` code into `(bit_buf, bit_count)`, flushing 4 bytes
    /// to `out` whenever `bit_count >= 32`. Returns the symbol's bit length (`1..=12`).
    #[inline(always)]
    fn push_code(
        &self,
        idx: usize,
        bit_buf: &mut u64,
        bit_count: &mut u32,
        out: &mut Vec<u8>,
    ) -> u32 {
        let len = u32::from(self.code_lens[idx]);
        assert!(len > 0, "encoded symbol must have a non-zero Huff12 code");
        *bit_buf |= u64::from(self.enc_codes[idx]) << *bit_count;
        *bit_count += len;
        if *bit_count >= 32 {
            out.extend_from_slice(&bit_buf.to_le_bytes()[..4]);
            *bit_buf >>= 32;
            *bit_count -= 32;
        }
        len
    }

    /// Pack a single row's symbol codes into the LSB-first bitstream accumulator, returning the
    /// exact number of bits written for this row.
    #[inline]
    pub(crate) fn pack_row_codes(
        &self,
        codes: &[u16],
        bit_buf: &mut u64,
        bit_count: &mut u32,
        out: &mut Vec<u8>,
    ) -> u32 {
        assert!(
            !self.enc_codes.is_empty(),
            "Huff12Tables::pack_row_codes requires encode tables (build_enc = true)"
        );
        let mut row_bits = 0u32;
        for &sym in codes {
            let len = self.push_code(usize::from(sym), bit_buf, bit_count, out);
            row_bits = row_bits
                .checked_add(len)
                .expect("Huff12 row bit length fits in u32");
        }
        row_bits
    }

    /// Flush any remaining buffered bits (`0..32`) into `out`, zero-padding the final partial byte.
    #[inline]
    pub(crate) fn flush_bits(bit_buf: u64, bit_count: u32, out: &mut Vec<u8>) {
        let mut buf = bit_buf;
        let mut rem = bit_count;
        while rem > 0 {
            out.push(buf.to_le_bytes()[0]);
            buf >>= 8;
            rem = rem.saturating_sub(8);
        }
    }

    /// Shared transcode kernel converting a fixed-width token stream (`read_tok(tok_idx) -> sym`)
    /// and per-row `tok_offsets` into an LSB-first `Huff12` bitstream, overwriting `tok_offsets`
    /// in place with cumulative per-row **bit** offsets.
    #[inline]
    fn transcode_stream(
        &self,
        tok_offsets: &mut [u32],
        out_stream: &mut Vec<u8>,
        read_tok: impl Fn(usize) -> usize,
    ) {
        assert!(
            !self.enc_codes.is_empty(),
            "Huff12Tables::transcode_stream requires encode tables (build_enc = true)"
        );
        if tok_offsets.is_empty() {
            return;
        }
        let mut bit_buf = 0u64;
        let mut bit_count = 0u32;
        let mut cum_bits = 0u32;
        let mut prev_tok = tok_offsets[0] as usize;
        tok_offsets[0] = 0;
        for slot in &mut tok_offsets[1..] {
            let end_tok = *slot as usize;
            let mut row_bits = 0u32;
            for tok_idx in prev_tok..end_tok {
                row_bits +=
                    self.push_code(read_tok(tok_idx), &mut bit_buf, &mut bit_count, out_stream);
            }
            cum_bits = cum_bits
                .checked_add(row_bits)
                .expect("Huff12 cumulative bit offsets fit in u32");
            *slot = cum_bits;
            prev_tok = end_tok;
        }
        Self::flush_bits(bit_buf, bit_count, out_stream);
    }

    /// Transcode a `U8` token stream + per-row `tok_offsets` into an LSB-first `Huff12` bitstream,
    /// overwriting `tok_offsets` in place with cumulative per-row **bit** offsets.
    pub(crate) fn transcode_u8_stream(
        &self,
        src_stream: &[u8],
        tok_offsets: &mut [u32],
        out_stream: &mut Vec<u8>,
    ) {
        self.transcode_stream(tok_offsets, out_stream, |ti| usize::from(src_stream[ti]));
    }

    /// Transcode a `U12` packed token stream + per-row `tok_offsets` into an LSB-first `Huff12`
    /// bitstream, overwriting `tok_offsets` in place with cumulative per-row **bit** offsets.
    pub(crate) fn transcode_u12_stream(
        &self,
        src_stream: &[u8],
        tok_offsets: &mut [u32],
        out_stream: &mut Vec<u8>,
    ) {
        self.transcode_stream(tok_offsets, out_stream, |ti| read_u12_token(src_stream, ti));
    }
}

/// Read the next 12 LSB-first bits starting at `bit_pos` in `stream` (zero-padded past end).
#[inline(always)]
#[must_use]
pub(crate) fn peek_12_bits(stream: &[u8], bit_pos: usize) -> usize {
    let byte_pos = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    if byte_pos + 4 <= stream.len() {
        let word = u32::from_le_bytes([
            stream[byte_pos],
            stream[byte_pos + 1],
            stream[byte_pos + 2],
            stream[byte_pos + 3],
        ]);
        ((word >> bit_off) as usize) & HUFF12_LUT_MASK
    } else {
        let mut word = 0u32;
        let avail = stream.len().saturating_sub(byte_pos).min(3);
        for i in 0..avail {
            word |= u32::from(stream[byte_pos + i]) << (i * 8);
        }
        ((word >> bit_off) as usize) & HUFF12_LUT_MASK
    }
}

/// Merge one Package-Merge level from `prev_weights` and sorted `active` leaves into `cur_weights`,
/// returning the cumulative leaf-count prefix vector `lp[k]` for `0..=cur_weights.len()`.
fn merge_package_level(
    active: &[(u64, u16)],
    prev_weights: &[u64],
    pkg_weights: &mut Vec<u64>,
    cur_weights: &mut Vec<u64>,
) -> Vec<u16> {
    let m = active.len();
    pkg_weights.clear();
    let pairs = prev_weights.len() / 2;
    for k in 0..pairs {
        pkg_weights.push(prev_weights[2 * k] + prev_weights[2 * k + 1]);
    }
    cur_weights.clear();
    let mut lp: Vec<u16> = Vec::with_capacity(m + pairs + 1);
    lp.push(0);
    let (mut li, mut pi) = (0usize, 0usize);
    while li < m && pi < pairs {
        if active[li].0 <= pkg_weights[pi] {
            cur_weights.push(active[li].0);
            li += 1;
        } else {
            cur_weights.push(pkg_weights[pi]);
            pi += 1;
        }
        lp.push(narrow(li));
    }
    while li < m {
        cur_weights.push(active[li].0);
        li += 1;
        lp.push(narrow(li));
    }
    while pi < pairs {
        cur_weights.push(pkg_weights[pi]);
        pi += 1;
        lp.push(narrow(li));
    }
    lp
}

/// Exact length-limited (`L_max = 12`) Huffman code lengths via Package-Merge.
///
/// Returns `Some((code_lens, total_bits))` when `2 <= used_count <= SYMBOLS_MAX`, or `None` when
/// fewer than 2 symbols have non-zero frequency.
#[must_use]
pub(crate) fn compute_code_lens(freqs: &[u32]) -> Option<(Vec<u8>, u64)> {
    assert!(
        freqs.len() <= SYMBOLS_MAX,
        "Huff12 frequency table must fit in SYMBOLS_MAX"
    );
    let mut active: Vec<(u64, u16)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(sym, &f)| (f > 0).then_some((u64::from(f), narrow(sym))))
        .collect();
    let m = active.len();
    if m < 2 {
        return None;
    }
    active.sort_unstable();

    let max_bits = usize::from(HUFF12_MAX_BITS);
    let mut leaf_prefix: Vec<Vec<u16>> = Vec::with_capacity(max_bits);
    let mut prev_weights: Vec<u64> = active.iter().map(|&(w, _)| w).collect();
    leaf_prefix.push((0..=m).map(narrow).collect());

    let mut pkg_weights: Vec<u64> = Vec::with_capacity(m);
    let mut cur_weights: Vec<u64> = Vec::with_capacity(2 * m);
    for _level in 1..max_bits {
        leaf_prefix.push(merge_package_level(
            &active,
            &prev_weights,
            &mut pkg_weights,
            &mut cur_weights,
        ));
        std::mem::swap(&mut prev_weights, &mut cur_weights);
    }

    let mut code_lens = vec![0u8; freqs.len()];
    let mut take = 2 * m - 2;
    for level in (0..max_bits).rev() {
        let num_leaves = usize::from(leaf_prefix[level][take]);
        for &(_, sym) in &active[..num_leaves] {
            code_lens[usize::from(sym)] += 1;
        }
        take = 2 * (take - num_leaves);
    }

    let mut total_bits = 0u64;
    let mut kraft_sum = 0u32;
    for (sym, &len) in code_lens.iter().enumerate() {
        if len > 0 {
            assert!(
                len <= HUFF12_MAX_BITS,
                "Package-Merge must cap code lengths at HUFF12_MAX_BITS"
            );
            total_bits += u64::from(freqs[sym]) * u64::from(len);
            kraft_sum += 1u32 << (HUFF12_MAX_BITS - len);
        }
    }
    assert_eq!(
        kraft_sum, HUFF12_KRAFT_SUM,
        "Package-Merge must produce a complete canonical Kraft sum"
    );
    Some((code_lens, total_bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_merge_handles_skewed_fibonacci_and_full_4096_alphabets() {
        // Fibonacci weights force standard Huffman depth > 12; Package-Merge must cap at 12.
        let mut fib = vec![1u32, 1u32];
        while fib.len() < 24 {
            let n = fib.len();
            fib.push(fib[n - 1] + fib[n - 2]);
        }
        let (lens, total_bits) = compute_code_lens(&fib).expect("valid 24-symbol table");
        assert!(lens.iter().all(|&l| (1..=12).contains(&l)));
        let tables = Huff12Tables::from_code_lens(lens.clone(), true).expect("valid canonical LUT");
        let mut expected_bits = 0u64;
        for (i, &f) in fib.iter().enumerate() {
            expected_bits += u64::from(f) * u64::from(lens[i]);
        }
        assert_eq!(total_bits, expected_bits);

        // Encode/decode every symbol in `fib` back-to-back.
        let codes: Vec<u16> = (0..narrow::<u16, _>(fib.len())).collect();
        let mut buf = 0u64;
        let mut cnt = 0u32;
        let mut stream = Vec::new();
        let written_bits = tables.pack_row_codes(&codes, &mut buf, &mut cnt, &mut stream);
        Huff12Tables::flush_bits(buf, cnt, &mut stream);
        let mut bit_pos = 0usize;
        for &expected_sym in &codes {
            let (sym, blen) = tables.decode_one(&stream, bit_pos);
            assert_eq!(sym, expected_sym);
            bit_pos += blen;
        }
        assert_eq!(bit_pos, written_bits as usize);

        // Full 4096-symbol uniform alphabet -> every code length must be 12.
        let full = vec![5u32; SYMBOLS_MAX];
        let (full_lens, full_bits) = compute_code_lens(&full).expect("4096-symbol table");
        assert!(full_lens.iter().all(|&l| l == 12));
        assert_eq!(full_bits, 5u64 * 12 * (SYMBOLS_MAX as u64));
        let full_tables = Huff12Tables::from_code_lens(full_lens, true).expect("valid 4096 LUT");
        assert_eq!(full_tables.lut().len(), HUFF12_LUT_LEN);
    }

    #[test]
    fn wire_rejects_corrupt_huff12_tables() {
        // 1-symbol table rejected.
        assert!(Huff12Tables::from_code_lens(vec![1, 0], false).is_err());
        // Overlong code (> 12) rejected.
        assert!(Huff12Tables::from_code_lens(vec![13, 1], false).is_err());
        // Under-subscribed Kraft sum rejected.
        assert!(Huff12Tables::from_code_lens(vec![2, 2], false).is_err());
        // Over-subscribed Kraft sum rejected.
        assert!(Huff12Tables::from_code_lens(vec![1, 1, 1], false).is_err());
        // Non-zero trailing padding nibble rejected.
        let bad_wire = [0x11u8, 0xF0u8]; // 3 symbols: [1, 1, 0] + non-zero hi nibble 0xF
        let mut reader = WireReader::new(&bad_wire);
        assert!(Huff12Tables::read_wire(&mut reader, 3).is_err());
    }
}
