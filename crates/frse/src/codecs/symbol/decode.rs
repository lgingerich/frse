//! Fixed-size 16B-stride `fearless_simd` and branchless random-access decoders for
//! `SymbolWidth::U8` and continuous bit-packed `SymbolWidth::U12`.
//!
//! # Trust requirement
//!
//! The fast decoders take codes straight from the payload: `U12` paths mask each code with
//! `& (N - 1)` so LLVM can drop table bounds checks, and `U8` codes index the 256-entry table
//! directly. Either is a no-op on valid streams, where every code is `< symbol_count`, and silent
//! repair (wrong bytes, no error) on any other. Every stream these decoders see is valid:
//! encoder output by construction (`SymbolEncoder::checked_code`), row payloads because
//! `FrseBlock::from_bytes` runs `SymbolTable::validate_rows_stream` before building a block, and
//! compressed anchor tables because they go through `SymbolTable::decode_checked`.
//! `FrseBlockRef` (including `from_bytes_trusted`) never decodes symbol payloads itself; it reaches
//! them only through `as_block`, which runs `from_bytes`. A new path that builds a block from
//! unvalidated symbol payloads must validate them first.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{PHRASE_LEN_MAX, SymbolTable, SymbolWidth, u12_byte_offset};
use crate::config::RESIDUAL_PADDING_BYTES;
use crate::errors::CodecError;
use crate::util::u64_to_usize;

// The `U12` fast paths read codes in 8-byte words; padding keeps a row's last word in the payload.
const _: () = assert!(RESIDUAL_PADDING_BYTES >= size_of::<u64>());

/// Mask applied to every phrase length before it advances an output offset. Lengths are at most
/// `PHRASE_LEN_MAX` (16), so the mask is a no-op on valid tables, but it lets LLVM prove each
/// advance is below 32: three advances plus a 16-byte store stay inside a 128-byte window
/// (`3 * 31 + 16 <= 128`), and one advance plus a store inside a 48-byte one, so the copies
/// compile without bounds checks.
const PHRASE_LEN_BOUND_MASK: u8 = 31;
const _: () = assert!(PHRASE_LEN_MAX <= PHRASE_LEN_BOUND_MASK);

/// Unpack 4 consecutive `U8` codes into `usize` table indices (`0..256`).
#[inline(always)]
fn unpack_u8_quad(chunk: [u8; 4]) -> [usize; 4] {
    [
        usize::from(chunk[0]),
        usize::from(chunk[1]),
        usize::from(chunk[2]),
        usize::from(chunk[3]),
    ]
}

/// Unpack 4 consecutive 12-bit `U12` codes masked to power-of-two table capacity `N`
/// (`N` in `{16, 64, 256, 512, 1024, 2048, 4096}`), shifted by `bit_shift` (`0` for even start
/// token, `4` for odd start token). Every valid code is `< symbol_count <= N`, so `& (N - 1)` is a
/// no-op on valid streams while letting LLVM statically elide table bounds checks.
#[inline(always)]
fn unpack_u12_quad<const N: usize>(chunk: [u8; 8], bit_shift: usize) -> [usize; 4] {
    // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
    let mask = (N - 1) as u64;
    let word = u64::from_le_bytes(chunk) >> bit_shift;
    [
        u64_to_usize(word & mask),
        u64_to_usize((word >> 12) & mask),
        u64_to_usize((word >> 24) & mask),
        u64_to_usize((word >> 36) & mask),
    ]
}

/// Emit 4 phrases into a proven 128B output window using scalar 16B copies (zero bounds checks).
#[inline(always)]
fn emit_four_tokens_128_scalar<const N: usize>(
    codes: [usize; 4],
    table: &[[u8; 16]; N],
    lens: &[u8; N],
    window: &mut [u8; 128],
) -> usize {
    window[0..16].copy_from_slice(&table[codes[0]]);
    let mut out_offset = usize::from(lens[codes[0]] & PHRASE_LEN_BOUND_MASK);
    window[out_offset..out_offset + 16].copy_from_slice(&table[codes[1]]);
    out_offset += usize::from(lens[codes[1]] & PHRASE_LEN_BOUND_MASK);
    window[out_offset..out_offset + 16].copy_from_slice(&table[codes[2]]);
    out_offset += usize::from(lens[codes[2]] & PHRASE_LEN_BOUND_MASK);
    window[out_offset..out_offset + 16].copy_from_slice(&table[codes[3]]);
    out_offset + usize::from(lens[codes[3]] & PHRASE_LEN_BOUND_MASK)
}

/// Emit 4 phrases into a proven 128B output window using `u8x16` SIMD stores (zero bounds checks).
#[inline(always)]
fn emit_four_tokens_128_simd<S: Simd, const N: usize>(
    simd: S,
    codes: [usize; 4],
    table: &[[u8; 16]; N],
    lens: &[u8; N],
    window: &mut [u8; 128],
) -> usize {
    u8x16::from_slice(simd, &table[codes[0]]).store_slice(&mut window[0..16]);
    let mut out_offset = usize::from(lens[codes[0]] & PHRASE_LEN_BOUND_MASK);
    u8x16::from_slice(simd, &table[codes[1]]).store_slice(&mut window[out_offset..out_offset + 16]);
    out_offset += usize::from(lens[codes[1]] & PHRASE_LEN_BOUND_MASK);
    u8x16::from_slice(simd, &table[codes[2]]).store_slice(&mut window[out_offset..out_offset + 16]);
    out_offset += usize::from(lens[codes[2]] & PHRASE_LEN_BOUND_MASK);
    u8x16::from_slice(simd, &table[codes[3]]).store_slice(&mut window[out_offset..out_offset + 16]);
    out_offset + usize::from(lens[codes[3]] & PHRASE_LEN_BOUND_MASK)
}

/// The payload bytes holding the whole 4-token quads of `token_start..token_end` (plus the two
/// bytes a final 8-byte quad load reads), clamped to the padded payload.
#[inline(always)]
fn u12_quad_stream(payload: &[u8], token_start: usize, token_end: usize) -> &[u8] {
    let quad_count = (token_end - token_start) / 4;
    if quad_count == 0 {
        return &[];
    }
    let byte_start = u12_byte_offset(token_start);
    let byte_end = (byte_start + quad_count * 6 + 2).min(payload.len());
    &payload[byte_start..byte_end]
}

/// Each quarter's next `W`-byte input chunk at its offset, or `None` once any quarter has fewer
/// than `W` bytes left (all four lookups run, as in a tuple of `get`s).
#[inline(always)]
fn four_quarter_chunks<const W: usize>(
    streams: [&[u8]; 4],
    offsets: [usize; 4],
) -> Option<[&[u8; W]; 4]> {
    let chunk = |quarter: usize| {
        streams[quarter]
            .get(offsets[quarter]..)
            .and_then(|slice| slice.first_chunk::<W>())
    };
    match (chunk(0), chunk(1), chunk(2), chunk(3)) {
        (Some(chunk0), Some(chunk1), Some(chunk2), Some(chunk3)) => {
            Some([chunk0, chunk1, chunk2, chunk3])
        }
        _ => None,
    }
}

/// Each quarter's 128-byte output window at its offset, or `None` once any quarter has fewer
/// than 128 bytes left.
#[inline(always)]
fn four_quarter_windows(
    [out0, out1, out2, out3]: [&mut [u8]; 4],
    [offset0, offset1, offset2, offset3]: [usize; 4],
) -> Option<[&mut [u8; 128]; 4]> {
    match (
        out0.get_mut(offset0..)
            .and_then(|slice| slice.first_chunk_mut::<128>()),
        out1.get_mut(offset1..)
            .and_then(|slice| slice.first_chunk_mut::<128>()),
        out2.get_mut(offset2..)
            .and_then(|slice| slice.first_chunk_mut::<128>()),
        out3.get_mut(offset3..)
            .and_then(|slice| slice.first_chunk_mut::<128>()),
    ) {
        (Some(window0), Some(window1), Some(window2), Some(window3)) => {
            Some([window0, window1, window2, window3])
        }
        _ => None,
    }
}

/// Emit 4 phrases per quarter across four disjoint 128B windows, interleaving token-by-token
/// across all four quarters for 4-way address-generation ILP with zero per-token bounds checks.
#[inline(always)]
fn emit_four_tokens_four_quarter_128_simd<S: Simd, const N: usize>(
    simd: S,
    codes: [[usize; 4]; 4],
    table: &[[u8; 16]; N],
    lens: &[u8; N],
    [window0, window1, window2, window3]: [&mut [u8; 128]; 4],
) -> [usize; 4] {
    let [codes0, codes1, codes2, codes3] = codes;
    u8x16::from_slice(simd, &table[codes0[0]]).store_slice(&mut window0[0..16]);
    u8x16::from_slice(simd, &table[codes1[0]]).store_slice(&mut window1[0..16]);
    u8x16::from_slice(simd, &table[codes2[0]]).store_slice(&mut window2[0..16]);
    u8x16::from_slice(simd, &table[codes3[0]]).store_slice(&mut window3[0..16]);
    let mut position0 = usize::from(lens[codes0[0]] & PHRASE_LEN_BOUND_MASK);
    let mut position1 = usize::from(lens[codes1[0]] & PHRASE_LEN_BOUND_MASK);
    let mut position2 = usize::from(lens[codes2[0]] & PHRASE_LEN_BOUND_MASK);
    let mut position3 = usize::from(lens[codes3[0]] & PHRASE_LEN_BOUND_MASK);

    macro_rules! emit_step {
        ($index:literal) => {
            u8x16::from_slice(simd, &table[codes0[$index]])
                .store_slice(&mut window0[position0..position0 + 16]);
            u8x16::from_slice(simd, &table[codes1[$index]])
                .store_slice(&mut window1[position1..position1 + 16]);
            u8x16::from_slice(simd, &table[codes2[$index]])
                .store_slice(&mut window2[position2..position2 + 16]);
            u8x16::from_slice(simd, &table[codes3[$index]])
                .store_slice(&mut window3[position3..position3 + 16]);
            position0 += usize::from(lens[codes0[$index]] & PHRASE_LEN_BOUND_MASK);
            position1 += usize::from(lens[codes1[$index]] & PHRASE_LEN_BOUND_MASK);
            position2 += usize::from(lens[codes2[$index]] & PHRASE_LEN_BOUND_MASK);
            position3 += usize::from(lens[codes3[$index]] & PHRASE_LEN_BOUND_MASK);
        };
    }
    emit_step!(1);
    emit_step!(2);
    emit_step!(3);
    [position0, position1, position2, position3]
}

impl SymbolTable {
    /// Validate and decode a contiguous slice `compressed` into `target[..expected_len]` in a
    /// single pass (used during deserialization of compressed anchor tables).
    pub(crate) fn decode_checked(
        &self,
        compressed: &[u8],
        expected_len: usize,
        target: &mut [u8],
    ) -> Result<(), CodecError> {
        if expected_len == 0 {
            return if compressed.is_empty() {
                Ok(())
            } else {
                Err(CodecError::CorruptBlock {
                    detail: "non-empty symbol payload for empty residual",
                })
            };
        }
        let symbol_count = usize::from(self.symbol_count);
        if symbol_count == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "Symbol residual present with empty symbol dictionary",
            });
        }
        if target.len() < expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        let target = &mut target[..expected_len];
        let mut position = 0usize;
        match self.width {
            SymbolWidth::U8 => {
                for &code in compressed {
                    let symbol_index = usize::from(code);
                    if symbol_index >= symbol_count {
                        return Err(CodecError::CorruptBlock {
                            detail: "U8 symbol code out of dictionary bounds",
                        });
                    }
                    self.decode_checked_phrase(symbol_index, target, &mut position)?;
                }
            }
            SymbolWidth::U12 => self.decode_checked_u12(compressed, target, &mut position)?,
        }
        assert!(
            position <= expected_len,
            "decode_checked_phrase rejects any phrase that runs past the row"
        );
        if position != expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        Ok(())
    }

    /// [`Self::decode_checked`] for `U12` codes: validated code pairs, then an optional trailing
    /// code whose padding nibble must be zero.
    fn decode_checked_u12(
        &self,
        compressed: &[u8],
        target: &mut [u8],
        position: &mut usize,
    ) -> Result<(), CodecError> {
        let symbol_count = usize::from(self.symbol_count);
        if compressed.len() % 3 == 1 {
            return Err(CodecError::CorruptBlock {
                detail: "invalid byte length in U12 symbol payload",
            });
        }
        let (triples, remainder) = compressed.as_chunks::<3>();
        for triple in triples {
            let (code0, code1) = unpack_u12_pair(*triple);
            if code0 >= symbol_count || code1 >= symbol_count {
                return Err(CodecError::CorruptBlock {
                    detail: "U12 symbol code out of dictionary bounds",
                });
            }
            self.decode_checked_phrase(code0, target, position)?;
            self.decode_checked_phrase(code1, target, position)?;
        }
        assert_ne!(
            remainder.len(),
            1,
            "a one-byte remainder (len % 3 == 1) was rejected above"
        );
        if remainder.len() == 2 {
            if remainder[1] >> 4 != 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-zero padding nibble after trailing U12 symbol code",
                });
            }
            let code0 = usize::from(remainder[0]) | ((usize::from(remainder[1]) & 0x0F) << 8);
            if code0 >= symbol_count {
                return Err(CodecError::CorruptBlock {
                    detail: "trailing U12 symbol code out of dictionary bounds",
                });
            }
            self.decode_checked_phrase(code0, target, position)?;
        }
        Ok(())
    }

    /// Copies in-bounds symbol `code`'s phrase to `target[*position..]` and advances `position`,
    /// rejecting a phrase that would run past `target` (the row's expected length).
    #[inline]
    fn decode_checked_phrase(
        &self,
        code: usize,
        target: &mut [u8],
        position: &mut usize,
    ) -> Result<(), CodecError> {
        let phrase = self.phrase(code);
        if phrase.len() > target.len() - *position {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        target[*position..*position + phrase.len()].copy_from_slice(phrase);
        *position += phrase.len();
        Ok(())
    }

    /// Branchless single-row random-access decode of token range `tokens` directly into
    /// pre-allocated `target` (caller ensures `target.len() >= decoded_len + 16` and `payload` has
    /// `+32B` tail padding). Zero table bounds checks and zero parity branches.
    #[inline(always)]
    pub(crate) fn decode_random_access_tokens(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        let decoded_len = match self.width {
            SymbolWidth::U8 => {
                let (table, lens) = self.tables_u8();
                let mut position = 0usize;
                for &code in &payload[tokens] {
                    let symbol_index = usize::from(code);
                    target[position..position + 16].copy_from_slice(&table[symbol_index]);
                    position += usize::from(lens[symbol_index]);
                }
                position
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), N => {
                    self.decode_random_access_u12_tier::<N>(payload, tokens, target)
                })
            }
        };
        assert!(
            decoded_len + usize::from(PHRASE_LEN_MAX) <= target.len(),
            "callers size target for the row plus one 16-byte phrase store"
        );
        decoded_len
    }

    /// Exact-capacity single-row random-access decode of token range `tokens` into `target`
    /// without requiring tail padding on either `target` or `payload`.
    ///
    /// Uses fast 16B-stride writes while `position + 16 <= target.len()` and switches to exact
    /// phrase copies only for the final `<= 15` bytes.
    #[inline]
    pub(crate) fn decode_random_access_tokens_exact(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        match self.width {
            SymbolWidth::U8 => {
                let (table, lens) = self.tables_u8();
                let mut position = 0usize;
                let Range {
                    start: mut token_index,
                    end: token_end,
                } = tokens;
                while token_index < token_end && position + 16 <= target.len() {
                    let symbol_index = usize::from(payload[token_index]);
                    target[position..position + 16].copy_from_slice(&table[symbol_index]);
                    position += usize::from(lens[symbol_index]);
                    token_index += 1;
                }
                while token_index < token_end {
                    let phrase = self.phrase(usize::from(payload[token_index]));
                    target[position..position + phrase.len()].copy_from_slice(phrase);
                    position += phrase.len();
                    token_index += 1;
                }
                position
            }
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                self.decode_random_access_u12_exact_tier::<N>(payload, tokens, target)
            }),
        }
    }

    #[inline]
    fn decode_random_access_u12_exact_tier<const N: usize>(
        &self,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        let (table, lens) = self.tables_array::<N>();
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        let mask = N - 1;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        let mut position = 0usize;
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
        {
            position += emit_four_tokens_128_scalar(
                unpack_u12_quad::<N>(*chunk, bit_shift),
                table,
                lens,
                window,
            );
            byte_offset += 6;
            token_index += 4;
        }
        while token_index < token_end && position + 16 <= target.len() {
            let code = read_u12_token(payload, token_index) & mask;
            target[position..position + 16].copy_from_slice(&table[code]);
            position += usize::from(lens[code]);
            token_index += 1;
        }
        while token_index < token_end {
            let phrase = self.phrase(read_u12_token(payload, token_index));
            target[position..position + phrase.len()].copy_from_slice(phrase);
            position += phrase.len();
            token_index += 1;
        }
        position
    }

    #[inline]
    fn decode_random_access_u12_tier<const N: usize>(
        &self,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        let (table, lens) = self.tables_array::<N>();
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        let mask = N - 1;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        let mut position = 0usize;
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
        {
            position += emit_four_tokens_128_scalar(
                unpack_u12_quad::<N>(*chunk, bit_shift),
                table,
                lens,
                window,
            );
            byte_offset += 6;
            token_index += 4;
        }
        while token_index + 2 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<4>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<48>())
        {
            let word = u32::from_le_bytes(*chunk) >> bit_shift;
            let code0 = word as usize & mask;
            let code1 = (word >> 12) as usize & mask;
            window[0..16].copy_from_slice(&table[code0]);
            let phrase0_len = usize::from(lens[code0] & PHRASE_LEN_BOUND_MASK);
            window[phrase0_len..phrase0_len + 16].copy_from_slice(&table[code1]);
            position += phrase0_len + usize::from(lens[code1] & PHRASE_LEN_BOUND_MASK);
            byte_offset += 3;
            token_index += 2;
        }
        while token_index < token_end {
            let code = read_u12_token(payload, token_index) & mask;
            target[position..position + 16].copy_from_slice(&table[code]);
            position += usize::from(lens[code]);
            token_index += 1;
        }
        position
    }

    /// Single-stream `U8` SIMD decode into `target` (caller ensures `target` has >= 16B tail
    /// padding).
    #[inline(always)]
    pub(crate) fn decode_u8_single<S: Simd>(
        &self,
        simd: S,
        compressed: &[u8],
        target: &mut [u8],
    ) -> usize {
        if compressed.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        let (table, lens) = self.tables_u8();
        let mut position = 0usize;
        for &code in compressed {
            let symbol_index = usize::from(code);
            u8x16::from_slice(simd, &table[symbol_index])
                .store_slice(&mut target[position..position + 16]);
            position += usize::from(lens[symbol_index]);
        }
        position
    }

    /// Single-stream `U12` SIMD decode of token range `tokens` into `target` (caller ensures
    /// `target` has >= 16B tail padding and `payload` has +32B tail padding).
    #[inline(always)]
    pub(crate) fn decode_u12_tokens_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        dispatch_u12_tier!(self.table_capacity(), N => {
            self.decode_u12_tokens_simd_tier::<S, N>(simd, payload, tokens, target)
        })
    }

    #[inline(always)]
    fn decode_u12_tokens_simd_tier<S: Simd, const N: usize>(
        &self,
        simd: S,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        let (table, lens) = self.tables_array::<N>();
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        let mask = N - 1;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        let mut position = 0usize;
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
        {
            let codes = unpack_u12_quad::<N>(*chunk, bit_shift);
            if let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
            {
                position += emit_four_tokens_128_simd(simd, codes, table, lens, window);
            } else {
                for code in codes {
                    u8x16::from_slice(simd, &table[code])
                        .store_slice(&mut target[position..position + 16]);
                    position += usize::from(lens[code]);
                }
            }
            byte_offset += 6;
            token_index += 4;
        }
        while token_index + 2 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<4>())
        {
            let word = u32::from_le_bytes(*chunk) >> bit_shift;
            let code0 = word as usize & mask;
            let code1 = (word >> 12) as usize & mask;
            u8x16::from_slice(simd, &table[code0])
                .store_slice(&mut target[position..position + 16]);
            position += usize::from(lens[code0]);
            u8x16::from_slice(simd, &table[code1])
                .store_slice(&mut target[position..position + 16]);
            position += usize::from(lens[code1]);
            byte_offset += 3;
            token_index += 2;
        }
        while token_index < token_end {
            let code = read_u12_token(payload, token_index) & mask;
            u8x16::from_slice(simd, &table[code]).store_slice(&mut target[position..position + 16]);
            position += usize::from(lens[code]);
            token_index += 1;
        }
        position
    }

    /// 4-quarter batched zero-bounds-check `fearless_simd` decoder for `U8`.
    #[inline(always)]
    pub(crate) fn decode_four_quarter_u8<S: Simd>(
        &self,
        simd: S,
        [
            (compressed0, quarter_out0),
            (compressed1, quarter_out1),
            (compressed2, quarter_out2),
            (compressed3, quarter_out3),
        ]: [(&[u8], &mut [u8]); 4],
    ) {
        let all_quarters_empty = compressed0.is_empty()
            && compressed1.is_empty()
            && compressed2.is_empty()
            && compressed3.is_empty();
        if self.symbol_count == 0 || all_quarters_empty {
            return;
        }
        let (table, lens) = self.tables_u8();
        let (mut input_offset0, mut input_offset1, mut input_offset2, mut input_offset3) =
            (0usize, 0usize, 0usize, 0usize);
        let (mut out_offset0, mut out_offset1, mut out_offset2, mut out_offset3) =
            (0usize, 0usize, 0usize, 0usize);

        // Batch 4 tokens per quarter into a proven 128B output window so LLVM elides every
        // per-token table and slice bounds check in safe Rust.
        while let Some([chunk0, chunk1, chunk2, chunk3]) = four_quarter_chunks::<4>(
            [compressed0, compressed1, compressed2, compressed3],
            [input_offset0, input_offset1, input_offset2, input_offset3],
        ) {
            let Some([window0, window1, window2, window3]) = four_quarter_windows(
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
                [out_offset0, out_offset1, out_offset2, out_offset3],
            ) else {
                break;
            };

            let advance = emit_four_tokens_four_quarter_128_simd(
                simd,
                [
                    unpack_u8_quad(*chunk0),
                    unpack_u8_quad(*chunk1),
                    unpack_u8_quad(*chunk2),
                    unpack_u8_quad(*chunk3),
                ],
                table,
                lens,
                [window0, window1, window2, window3],
            );
            out_offset0 += advance[0];
            out_offset1 += advance[1];
            out_offset2 += advance[2];
            out_offset3 += advance[3];
            input_offset0 += 4;
            input_offset1 += 4;
            input_offset2 += 4;
            input_offset3 += 4;
        }

        for (compressed, quarter_out, input_offset, out_offset) in [
            (compressed0, quarter_out0, input_offset0, out_offset0),
            (compressed1, quarter_out1, input_offset1, out_offset1),
            (compressed2, quarter_out2, input_offset2, out_offset2),
            (compressed3, quarter_out3, input_offset3, out_offset3),
        ] {
            self.finish_u8_quarter(simd, &compressed[input_offset..], quarter_out, out_offset);
        }
    }

    /// Flat 4-quarter continuous `U12` decoder using branchless 64-bit word unpacking
    /// (`u64 >> ((token_start & 1) * 4)`, 4 tokens per 6B advance) and batched 128B output windows
    /// for zero per-token bounds checks.
    #[inline(always)]
    pub(crate) fn decode_four_quarter_u12<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        quarters: [(Range<usize>, &mut [u8]); 4],
    ) {
        if self.symbol_count == 0 || quarters.iter().all(|(tokens, _)| tokens.is_empty()) {
            return;
        }
        dispatch_u12_tier!(self.table_capacity(), N => {
            self.decode_four_quarter_u12_tier::<S, N>(simd, payload, quarters)
        });
    }

    #[inline(always)]
    fn decode_four_quarter_u12_tier<S: Simd, const N: usize>(
        &self,
        simd: S,
        payload: &[u8],
        [
            (tokens0, quarter_out0),
            (tokens1, quarter_out1),
            (tokens2, quarter_out2),
            (tokens3, quarter_out3),
        ]: [(Range<usize>, &mut [u8]); 4],
    ) {
        let (token_start0, token_end0) = (tokens0.start, tokens0.end);
        let (token_start1, token_end1) = (tokens1.start, tokens1.end);
        let (token_start2, token_end2) = (tokens2.start, tokens2.end);
        let (token_start3, token_end3) = (tokens3.start, tokens3.end);
        let (table, lens) = self.tables_array::<N>();
        let (shift0, shift1, shift2, shift3) = (
            (token_start0 & 1) * 4,
            (token_start1 & 1) * 4,
            (token_start2 & 1) * 4,
            (token_start3 & 1) * 4,
        );

        let stream0 = u12_quad_stream(payload, token_start0, token_end0);
        let stream1 = u12_quad_stream(payload, token_start1, token_end1);
        let stream2 = u12_quad_stream(payload, token_start2, token_end2);
        let stream3 = u12_quad_stream(payload, token_start3, token_end3);
        let (mut byte0, mut byte1, mut byte2, mut byte3) = (0usize, 0usize, 0usize, 0usize);
        let (mut out_offset0, mut out_offset1, mut out_offset2, mut out_offset3) =
            (0usize, 0usize, 0usize, 0usize);

        while let Some([chunk0, chunk1, chunk2, chunk3]) = four_quarter_chunks::<8>(
            [stream0, stream1, stream2, stream3],
            [byte0, byte1, byte2, byte3],
        ) {
            let Some([window0, window1, window2, window3]) = four_quarter_windows(
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
                [out_offset0, out_offset1, out_offset2, out_offset3],
            ) else {
                break;
            };

            let advance = emit_four_tokens_four_quarter_128_simd(
                simd,
                [
                    unpack_u12_quad::<N>(*chunk0, shift0),
                    unpack_u12_quad::<N>(*chunk1, shift1),
                    unpack_u12_quad::<N>(*chunk2, shift2),
                    unpack_u12_quad::<N>(*chunk3, shift3),
                ],
                table,
                lens,
                [window0, window1, window2, window3],
            );
            out_offset0 += advance[0];
            out_offset1 += advance[1];
            out_offset2 += advance[2];
            out_offset3 += advance[3];
            byte0 += 6;
            byte1 += 6;
            byte2 += 6;
            byte3 += 6;
        }

        // Exact division: every lane advanced from 0 in whole 6-byte quads (4 tokens). Not
        // asserted: an assert here, or a shared quad counter, shifts code layout and cost ~18%
        // on the unrelated 7_Utf8Multibyte `starts_with` benchmark.
        for (tokens, quarter_out, byte, out_offset) in [
            (token_start0..token_end0, quarter_out0, byte0, out_offset0),
            (token_start1..token_end1, quarter_out1, byte1, out_offset1),
            (token_start2..token_end2, quarter_out2, byte2, out_offset2),
            (token_start3..token_end3, quarter_out3, byte3, out_offset3),
        ] {
            self.finish_u12_quarter_tier::<S, N>(
                simd,
                payload,
                tokens.start + (byte / 6) * 4..tokens.end,
                quarter_out,
                out_offset,
            );
        }
    }

    #[inline(always)]
    fn finish_u8_quarter<S: Simd>(
        &self,
        simd: S,
        compressed: &[u8],
        target: &mut [u8],
        mut position: usize,
    ) {
        let (table, lens) = self.tables_u8();
        let mut token_index = 0usize;
        while let Some(chunk) = compressed
            .get(token_index..)
            .and_then(|slice| slice.first_chunk::<4>())
        {
            let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
            else {
                break;
            };
            position +=
                emit_four_tokens_128_simd(simd, unpack_u8_quad(*chunk), table, lens, window);
            token_index += 4;
        }
        while token_index < compressed.len() && position + 16 <= target.len() {
            let code = usize::from(compressed[token_index]);
            u8x16::from_slice(simd, &table[code]).store_slice(&mut target[position..position + 16]);
            position += usize::from(lens[code]);
            token_index += 1;
        }
        self.finish_u8_safe(&compressed[token_index..], target, position);
    }

    #[inline(always)]
    fn finish_u12_quarter_tier<S: Simd, const N: usize>(
        &self,
        simd: S,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        target: &mut [u8],
        mut position: usize,
    ) {
        let (table, lens) = self.tables_array::<N>();
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        let mask = N - 1;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
        {
            position += emit_four_tokens_128_simd(
                simd,
                unpack_u12_quad::<N>(*chunk, bit_shift),
                table,
                lens,
                window,
            );
            byte_offset += 6;
            token_index += 4;
        }
        while token_index < token_end && position + 16 <= target.len() {
            let code = read_u12_token(payload, token_index) & mask;
            u8x16::from_slice(simd, &table[code]).store_slice(&mut target[position..position + 16]);
            position += usize::from(lens[code]);
            token_index += 1;
        }
        self.finish_u12_safe(payload, token_index..token_end, target, position);
    }

    #[inline(always)]
    pub(crate) fn finish_u8_safe(&self, compressed: &[u8], target: &mut [u8], mut position: usize) {
        for &code in compressed {
            let phrase = self.phrase(usize::from(code));
            target[position..position + phrase.len()].copy_from_slice(phrase);
            position += phrase.len();
        }
    }

    #[inline(always)]
    pub(crate) fn finish_u12_safe(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
        mut position: usize,
    ) {
        for token_index in tokens {
            let phrase = self.phrase(read_u12_token(payload, token_index));
            target[position..position + phrase.len()].copy_from_slice(phrase);
            position += phrase.len();
        }
    }
}

/// Branchless single 12-bit token read at arbitrary (even or odd) token index `token_index`.
#[inline(always)]
pub(super) fn read_u12_token(payload: &[u8], token_index: usize) -> usize {
    let byte_offset = u12_byte_offset(token_index);
    let word = u16::from_le_bytes([payload[byte_offset], payload[byte_offset + 1]]);
    usize::from((word >> ((token_index & 1) * 4)) & 0x0FFF)
}

/// Unpack a 3-byte little-endian 12-bit pair `(code0, code1)` (both guaranteed `< 4096`).
#[inline(always)]
pub(super) fn unpack_u12_pair(triple: [u8; 3]) -> (usize, usize) {
    let (byte0, byte1, byte2) = (
        usize::from(triple[0]),
        usize::from(triple[1]),
        usize::from(triple[2]),
    );
    let code0 = byte0 | ((byte1 & 0x0F) << 8);
    let code1 = (byte1 >> 4) | (byte2 << 4);
    (code0, code1)
}
