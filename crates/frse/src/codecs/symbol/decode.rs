//! Fixed-size 16B-stride `fearless_simd` and branchless random-access decoders for
//! `SymbolWidth::U8` and continuous bit-packed `SymbolWidth::U12`.
//!
//! # Trust requirement
//!
//! The fast decoders take codes straight from the payload: `U12` paths mask each code with
//! `& (N - 1)` so LLVM can drop table bounds checks, and `U8` codes index the 256-entry table
//! directly. Either is a no-op on valid streams, where every code is `< symbol_count`, and silent
//! repair (wrong bytes, no error) on any other. Every stream these decoders see is valid:
//! encoder output by construction (`SymbolEncoder::checked_code`), untrusted row payloads because
//! `FrseBlock::from_bytes` runs `SymbolTable::validate_rows_stream` before building a block,
//! untrusted compressed anchor tables because they go through `SymbolTable::decode_checked`, and
//! trusted loads (`FrseBlock::from_bytes_trusted` / `FrseBlockRef`) because the caller vouches
//! for page integrity (e.g. via storage or page-cache checksums). A new path that builds a block
//! from unvalidated untrusted symbol payloads must validate them first.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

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

impl SymbolTable {
    /// Validate and decode a contiguous slice `compressed` into pre-sized `out`
    /// (`out.len() >= expected_len + PHRASE_LEN_MAX`), verifying every symbol code, `U12`
    /// framing, and that the decoded length equals `expected_len`.
    pub(crate) fn decode_checked(
        &self,
        compressed: &[u8],
        expected_len: usize,
        out: &mut [u8],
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
        assert!(
            out.len() >= expected_len + usize::from(PHRASE_LEN_MAX),
            "caller pre-sizes out with tail padding for 16-byte stores"
        );
        let out = &mut out[..expected_len + usize::from(PHRASE_LEN_MAX)];
        let table = &self.table16[..symbol_count];
        let lens = &self.lens_pad[..symbol_count];
        let pos = match self.width {
            SymbolWidth::U8 => {
                let mut pos = 0usize;
                for &code in compressed {
                    let symbol_index = usize::from(code);
                    if symbol_index >= symbol_count {
                        return Err(CodecError::CorruptBlock {
                            detail: "U8 symbol code out of dictionary bounds",
                        });
                    }
                    decode_checked_phrase(table, lens, symbol_index, out, &mut pos, expected_len)?;
                }
                pos
            }
            SymbolWidth::U12 => decode_checked_u12(table, lens, compressed, out, expected_len)?,
        };
        assert!(
            pos <= expected_len,
            "decode_checked rejects any phrase that runs past the row"
        );
        if pos != expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        Ok(())
    }

    /// Fast SIMD decode of a trusted contiguous slice `compressed` into pre-sized `out`
    /// (`out.len() >= expected_len + PHRASE_LEN_MAX`), verifying that the decoded length equals
    /// `expected_len`.
    pub(crate) fn decode_trusted(
        &self,
        compressed: &[u8],
        expected_len: usize,
        out: &mut [u8],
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
        if self.symbol_count == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "Symbol residual present with empty symbol dictionary",
            });
        }
        assert!(
            out.len() >= expected_len + usize::from(PHRASE_LEN_MAX),
            "caller pre-sizes out with tail padding for 16-byte stores"
        );
        let token_count = match self.width {
            SymbolWidth::U8 => compressed.len(),
            SymbolWidth::U12 => {
                let rem = compressed.len() % 3;
                if rem == 1 {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid byte length in U12 symbol payload",
                    });
                }
                (compressed.len() / 3) * 2 + usize::from(rem == 2)
            }
        };
        let decoded = dispatch!(Level::new(), simd => {
            self.decode_stream::<false, false, _>(
                SimdEmitter(simd),
                compressed,
                0..token_count,
                0,
                out,
            )
        });
        if decoded != expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        Ok(())
    }

    /// Fast SIMD prefix decode of a trusted contiguous slice `compressed` into pre-sized `out`
    /// (`out.len() >= target_len + 128`), stopping as soon as at least `target_len` decoded bytes
    /// have been written to `out[..target_len]`.
    pub(crate) fn decode_trusted_prefix(
        &self,
        compressed: &[u8],
        target_len: usize,
        out: &mut [u8],
    ) -> Result<(), CodecError> {
        if target_len == 0 {
            return Ok(());
        }
        if self.symbol_count == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "Symbol residual present with empty symbol dictionary",
            });
        }
        assert!(
            out.len() >= target_len + 128,
            "caller pre-sizes out with 128-byte tail slack for 4-token SIMD quad stores"
        );
        let token_count = match self.width {
            SymbolWidth::U8 => compressed.len(),
            SymbolWidth::U12 => {
                let rem = compressed.len() % 3;
                if rem == 1 {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid byte length in U12 symbol payload",
                    });
                }
                (compressed.len() / 3) * 2 + usize::from(rem == 2)
            }
        };
        let decoded = dispatch!(Level::new(), simd => {
            self.decode_stream::<false, true, _>(
                SimdEmitter(simd),
                compressed,
                0..token_count,
                target_len,
                out,
            )
        });
        if decoded < target_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length shorter than requested prefix",
            });
        }
        Ok(())
    }

    /// Branchless single-row random-access decode of token range `tokens` directly into `target`
    /// with zero table bounds checks and zero parity branches.
    ///
    /// When `EXACT` is `false`, the caller ensures `target.len() >= decoded_len + 16`; when
    /// `EXACT` is `true`, no tail padding is required on `target` (fast 16B-stride writes are used
    /// while `position + 16 <= target.len()`, switching to exact phrase copies only for the final
    /// `<= 15` bytes). Tail padding (`+32B`) on `payload` is a performance hint (keeps final `U12`
    /// word loads on the fast path), not a safety requirement.
    #[inline(always)]
    pub(crate) fn decode_random_access_tokens<const EXACT: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        let decoded_len =
            self.decode_stream::<EXACT, false, _>(ScalarEmitter, payload, tokens, 0, target);
        if !EXACT {
            assert!(
                decoded_len + usize::from(PHRASE_LEN_MAX) <= target.len(),
                "callers size target for the row plus one 16-byte phrase store"
            );
        }
        decoded_len
    }

    /// Decode token range `tokens` from `payload` into `target` using 128B batched SIMD windows,
    /// falling back to 16B stores and then exact copies near the end.
    #[inline(always)]
    pub(crate) fn decode_tokens_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        let _ = self.decode_stream::<true, false, _>(SimdEmitter(simd), payload, tokens, 0, target);
    }

    /// Read a single token code (`U8` or `U12`) at `token_index` from `payload`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn token_at(&self, payload: &[u8], token_index: usize) -> usize {
        match self.width {
            SymbolWidth::U8 => usize::from(payload[token_index]),
            SymbolWidth::U12 => read_u12_token(payload, token_index),
        }
    }

    /// Unified single-stream decoder across `U8` and `U12` tiers, parameterized over exact tail
    /// handling (`EXACT`), optional prefix early-stop (`STOP_AT_LEN`), and scalar vs. SIMD
    /// 16-byte phrase emission (`E`).
    #[inline(always)]
    fn decode_stream<const EXACT: bool, const STOP_AT_LEN: bool, E: PhraseEmitter>(
        &self,
        emitter: E,
        payload: &[u8],
        tokens: Range<usize>,
        stop_len: usize,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        match self.width {
            SymbolWidth::U8 => self.decode_u8_stream::<EXACT, STOP_AT_LEN, _>(
                emitter,
                &payload[tokens],
                stop_len,
                target,
            ),
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                self.decode_u12_stream_tier::<N, EXACT, STOP_AT_LEN, _>(
                    emitter, payload, tokens, stop_len, target,
                )
            }),
        }
    }

    /// Unified single-stream `U8` decoder (4-token 128B quads, 1-token 16B stores, and exact tail
    /// copies when `EXACT = true`), parameterized over scalar vs. SIMD emission.
    #[inline(always)]
    fn decode_u8_stream<const EXACT: bool, const STOP_AT_LEN: bool, E: PhraseEmitter>(
        &self,
        emitter: E,
        compressed: &[u8],
        stop_len: usize,
        target: &mut [u8],
    ) -> usize {
        if compressed.is_empty() || self.symbol_count == 0 {
            return 0;
        }
        let (table, lens) = self.tables_u8();
        let mut token_index = 0usize;
        let mut position = 0usize;
        while (!STOP_AT_LEN || position < stop_len)
            && let Some(chunk) = compressed
                .get(token_index..)
                .and_then(|slice| slice.first_chunk::<4>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
        {
            position += emit_four_tokens_128(emitter, unpack_u8_quad(*chunk), table, lens, window);
            token_index += 4;
        }
        if EXACT {
            while token_index < compressed.len()
                && (!STOP_AT_LEN || position < stop_len)
                && position + 16 <= target.len()
            {
                let code = usize::from(compressed[token_index]);
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
                token_index += 1;
            }
            for &code in &compressed[token_index..] {
                if STOP_AT_LEN && position >= stop_len {
                    break;
                }
                let phrase = self.phrase(usize::from(code));
                target[position..position + phrase.len()].copy_from_slice(phrase);
                position += phrase.len();
            }
        } else {
            for &code in &compressed[token_index..] {
                if STOP_AT_LEN && position >= stop_len {
                    break;
                }
                let code = usize::from(code);
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
            }
        }
        position
    }

    /// Unified single-stream `U12` decoder for tier capacity `N` (4-token 128B quads, 2-token 48B
    /// pairs, and 1-token tail). When `EXACT` is `true`, switches to exact phrase copies once
    /// fewer than 16 bytes remain in `target` (no tail padding required on `target` or `payload`).
    #[inline(always)]
    fn decode_u12_stream_tier<
        const N: usize,
        const EXACT: bool,
        const STOP_AT_LEN: bool,
        E: PhraseEmitter,
    >(
        &self,
        emitter: E,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        stop_len: usize,
        target: &mut [u8],
    ) -> usize {
        let (table, lens) = self.tables_array::<N>();
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        let mask = N - 1;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        let mut position = 0usize;
        while (!STOP_AT_LEN || position < stop_len)
            && token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
        {
            position += emit_four_tokens_128(
                emitter,
                unpack_u12_quad::<N>(*chunk, bit_shift),
                table,
                lens,
                window,
            );
            byte_offset += 6;
            token_index += 4;
        }
        while (!STOP_AT_LEN || position < stop_len)
            && token_index + 2 <= token_end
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
            emitter.store_16(&table[code0], &mut window[0..16]);
            let phrase0_len = usize::from(lens[code0] & PHRASE_LEN_BOUND_MASK);
            emitter.store_16(&table[code1], &mut window[phrase0_len..phrase0_len + 16]);
            position += phrase0_len + usize::from(lens[code1] & PHRASE_LEN_BOUND_MASK);
            byte_offset += 3;
            token_index += 2;
        }
        if EXACT {
            while token_index < token_end
                && (!STOP_AT_LEN || position < stop_len)
                && position + 16 <= target.len()
            {
                let code = read_u12_token(payload, token_index) & mask;
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
                token_index += 1;
            }
            while token_index < token_end && (!STOP_AT_LEN || position < stop_len) {
                let phrase = self.phrase(read_u12_token(payload, token_index));
                target[position..position + phrase.len()].copy_from_slice(phrase);
                position += phrase.len();
                token_index += 1;
            }
        } else {
            while token_index < token_end && (!STOP_AT_LEN || position < stop_len) {
                let code = read_u12_token(payload, token_index) & mask;
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
                token_index += 1;
            }
        }
        position
    }

    /// 4-quarter batched zero-bounds-check `fearless_simd` decoder for `U8` and `U12`.
    #[inline(always)]
    pub(crate) fn decode_four_quarter<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        quarters: [(Range<usize>, &mut [u8]); 4],
    ) {
        if self.symbol_count == 0 || quarters.iter().all(|(tokens, _)| tokens.is_empty()) {
            return;
        }
        match self.width {
            SymbolWidth::U8 => self.decode_four_quarter_u8(simd, payload, quarters),
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                self.decode_four_quarter_u12_tier::<S, N>(simd, payload, quarters)
            }),
        }
    }

    #[inline(always)]
    fn decode_four_quarter_u8<S: Simd>(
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
        let (table, lens) = self.tables_u8();
        let (compressed0, compressed1, compressed2, compressed3) = (
            &payload[tokens0],
            &payload[tokens1],
            &payload[tokens2],
            &payload[tokens3],
        );
        let (decoded_tokens, [out_offset0, out_offset1, out_offset2, out_offset3]) =
            decode_four_quarter_quads::<S, 256, 4, 4>(
                simd,
                [compressed0, compressed1, compressed2, compressed3],
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
                table,
                lens,
                |[chunk0, chunk1, chunk2, chunk3]| {
                    [
                        unpack_u8_quad(*chunk0),
                        unpack_u8_quad(*chunk1),
                        unpack_u8_quad(*chunk2),
                        unpack_u8_quad(*chunk3),
                    ]
                },
            );

        for (compressed, quarter_out, out_offset) in [
            (compressed0, quarter_out0, out_offset0),
            (compressed1, quarter_out1, out_offset1),
            (compressed2, quarter_out2, out_offset2),
            (compressed3, quarter_out3, out_offset3),
        ] {
            self.decode_u8_simd(
                simd,
                &compressed[decoded_tokens..],
                &mut quarter_out[out_offset..],
            );
        }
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
        let (table, lens) = self.tables_array::<N>();
        let (shift0, shift1, shift2, shift3) = (
            (tokens0.start & 1) * 4,
            (tokens1.start & 1) * 4,
            (tokens2.start & 1) * 4,
            (tokens3.start & 1) * 4,
        );
        let streams = [
            u12_quad_stream(payload, tokens0.start, tokens0.end),
            u12_quad_stream(payload, tokens1.start, tokens1.end),
            u12_quad_stream(payload, tokens2.start, tokens2.end),
            u12_quad_stream(payload, tokens3.start, tokens3.end),
        ];
        let (decoded_tokens, [out_offset0, out_offset1, out_offset2, out_offset3]) =
            decode_four_quarter_quads::<S, N, 8, 6>(
                simd,
                streams,
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
                table,
                lens,
                |[chunk0, chunk1, chunk2, chunk3]| {
                    [
                        unpack_u12_quad::<N>(*chunk0, shift0),
                        unpack_u12_quad::<N>(*chunk1, shift1),
                        unpack_u12_quad::<N>(*chunk2, shift2),
                        unpack_u12_quad::<N>(*chunk3, shift3),
                    ]
                },
            );

        for (tokens, quarter_out, out_offset) in [
            (tokens0, quarter_out0, out_offset0),
            (tokens1, quarter_out1, out_offset1),
            (tokens2, quarter_out2, out_offset2),
            (tokens3, quarter_out3, out_offset3),
        ] {
            self.decode_u12_stream_tier::<N, true, false, _>(
                SimdEmitter(simd),
                payload,
                tokens.start + decoded_tokens..tokens.end,
                0,
                &mut quarter_out[out_offset..],
            );
        }
    }

    /// Decode a `U8` token slice into `target` using 128B batched SIMD windows, falling back to
    /// 16B stores and then exact copies near the end.
    #[inline(always)]
    pub(crate) fn decode_u8_simd<S: Simd>(&self, simd: S, compressed: &[u8], target: &mut [u8]) {
        let _ = self.decode_u8_stream::<true, false, _>(SimdEmitter(simd), compressed, 0, target);
    }

    /// Decode a `U12` token range from `payload` into `target` using 128B batched SIMD windows,
    /// falling back to 16B stores and then exact copies near the end.
    #[inline(always)]
    pub(crate) fn decode_u12_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        if tokens.is_empty() || self.symbol_count == 0 {
            return;
        }
        dispatch_u12_tier!(self.table_capacity(), N => {
            self.decode_u12_stream_tier::<N, true, false, _>(
                SimdEmitter(simd),
                payload,
                tokens,
                0,
                target,
            );
        });
    }
}

/// [`SymbolTable::decode_checked`] for `U12` codes: validated code pairs, then an optional
/// trailing code whose padding nibble must be zero.
#[inline]
fn decode_checked_u12(
    table: &[[u8; 16]],
    lens: &[u8],
    compressed: &[u8],
    out: &mut [u8],
    expected_len: usize,
) -> Result<usize, CodecError> {
    let symbol_count = table.len();
    assert_eq!(
        lens.len(),
        symbol_count,
        "lens and table share symbol_count"
    );
    if compressed.len() % 3 == 1 {
        return Err(CodecError::CorruptBlock {
            detail: "invalid byte length in U12 symbol payload",
        });
    }
    let mut pos = 0usize;
    let (triples, remainder) = compressed.as_chunks::<3>();
    for triple in triples {
        let (code0, code1) = unpack_u12_pair(*triple);
        if code0 >= symbol_count || code1 >= symbol_count {
            return Err(CodecError::CorruptBlock {
                detail: "U12 symbol code out of dictionary bounds",
            });
        }
        let len0 = usize::from(lens[code0]);
        let len1 = usize::from(lens[code1]);
        let next = pos + len0 + len1;
        if next > expected_len {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        out[pos..pos + 16].copy_from_slice(&table[code0]);
        out[pos + len0..pos + len0 + 16].copy_from_slice(&table[code1]);
        pos = next;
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
        decode_checked_phrase(table, lens, code0, out, &mut pos, expected_len)?;
    }
    Ok(pos)
}

/// Writes in-bounds symbol `code`'s 16-byte phrase slot into `out` at `*pos` and advances `*pos`
/// by the phrase length, rejecting a phrase that would push `*pos` past `expected_len`.
#[inline(always)]
fn decode_checked_phrase(
    table: &[[u8; 16]],
    lens: &[u8],
    code: usize,
    out: &mut [u8],
    pos: &mut usize,
    expected_len: usize,
) -> Result<(), CodecError> {
    let phrase_len = usize::from(lens[code]);
    let next = *pos + phrase_len;
    if next > expected_len {
        return Err(CodecError::CorruptBlock {
            detail: "symbol payload decoded length does not match row length",
        });
    }
    out[*pos..*pos + 16].copy_from_slice(&table[code]);
    *pos = next;
    Ok(())
}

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

/// 16-byte phrase store strategy for single-stream symbol decoding: scalar slice copies
/// (`ScalarEmitter`) or `u8x16` SIMD stores (`SimdEmitter`).
trait PhraseEmitter: Copy {
    fn store_16(self, phrase: &[u8; 16], target: &mut [u8]);
}

#[derive(Clone, Copy)]
struct ScalarEmitter;

impl PhraseEmitter for ScalarEmitter {
    #[inline(always)]
    fn store_16(self, phrase: &[u8; 16], target: &mut [u8]) {
        target[..16].copy_from_slice(phrase);
    }
}

#[derive(Clone, Copy)]
struct SimdEmitter<S: Simd>(S);

impl<S: Simd> PhraseEmitter for SimdEmitter<S> {
    #[inline(always)]
    fn store_16(self, phrase: &[u8; 16], target: &mut [u8]) {
        u8x16::from_slice(self.0, phrase).store_slice(&mut target[..16]);
    }
}

/// Emit 4 phrases into a proven 128B output window (zero bounds checks).
#[inline(always)]
fn emit_four_tokens_128<const N: usize, E: PhraseEmitter>(
    emitter: E,
    codes: [usize; 4],
    table: &[[u8; 16]; N],
    lens: &[u8; N],
    window: &mut [u8; 128],
) -> usize {
    emitter.store_16(&table[codes[0]], &mut window[0..16]);
    let mut out_offset = usize::from(lens[codes[0]] & PHRASE_LEN_BOUND_MASK);
    emitter.store_16(&table[codes[1]], &mut window[out_offset..out_offset + 16]);
    out_offset += usize::from(lens[codes[1]] & PHRASE_LEN_BOUND_MASK);
    emitter.store_16(&table[codes[2]], &mut window[out_offset..out_offset + 16]);
    out_offset += usize::from(lens[codes[2]] & PHRASE_LEN_BOUND_MASK);
    emitter.store_16(&table[codes[3]], &mut window[out_offset..out_offset + 16]);
    out_offset + usize::from(lens[codes[3]] & PHRASE_LEN_BOUND_MASK)
}

/// Run the batched 4-quarter 128B-window SIMD loop, advancing each quarter by `STRIDE` input bytes
/// (4 tokens) per `W`-byte chunk until any quarter runs out of input chunks or 128B output space.
/// Returns `(decoded_tokens_per_quarter, out_offsets)`.
#[inline(always)]
fn decode_four_quarter_quads<S: Simd, const N: usize, const W: usize, const STRIDE: usize>(
    simd: S,
    streams: [&[u8]; 4],
    [quarter_out0, quarter_out1, quarter_out2, quarter_out3]: [&mut [u8]; 4],
    table: &[[u8; 16]; N],
    lens: &[u8; N],
    unpack: impl Fn([&[u8; W]; 4]) -> [[usize; 4]; 4],
) -> (usize, [usize; 4]) {
    let mut quad_count = 0usize;
    let (mut out_offset0, mut out_offset1, mut out_offset2, mut out_offset3) =
        (0usize, 0usize, 0usize, 0usize);

    // Batch 4 tokens per quarter into a proven 128B output window so LLVM elides every
    // per-token table and slice bounds check in safe Rust.
    while let Some(chunks) = four_quarter_chunks::<W>(streams, [quad_count * STRIDE; 4]) {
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
            unpack(chunks),
            table,
            lens,
            [window0, window1, window2, window3],
        );
        out_offset0 += advance[0];
        out_offset1 += advance[1];
        out_offset2 += advance[2];
        out_offset3 += advance[3];
        quad_count += 1;
    }

    (
        quad_count * 4,
        [out_offset0, out_offset1, out_offset2, out_offset3],
    )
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
    byte_offsets: [usize; 4],
) -> Option<[&[u8; W]; 4]> {
    let chunk = |quarter: usize| {
        streams[quarter]
            .get(byte_offsets[quarter]..)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::symbol::symbol_table_capacity;
    use crate::util::narrow;

    #[test]
    fn u8_single_and_random_access_decode_batched_and_tails() {
        let phrases: Vec<Vec<u8>> = (0..32usize)
            .map(|i| {
                (0..(i % 16) + 1)
                    .map(|j| b'a' + narrow::<u8, _>((i * 7 + j * 3) % 26))
                    .collect()
            })
            .collect();
        let cap = symbol_table_capacity(SymbolWidth::U8, phrases.len());
        let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
        for (i, p) in phrases.iter().enumerate() {
            lens_pad[i] = narrow(p.len());
            table16[i][..p.len()].copy_from_slice(p);
        }
        let table = SymbolTable::new(
            SymbolWidth::U8,
            lens_pad,
            table16,
            narrow(phrases.len()),
            16,
        );

        for count in [0usize, 1, 3, 4, 7, 8, 64, 67] {
            let tokens: Vec<u8> = (0..count)
                .map(|i| narrow((i * 5 + 3) % phrases.len()))
                .collect();
            let expected: Vec<u8> = tokens
                .iter()
                .flat_map(|&c| phrases[usize::from(c)].iter().copied())
                .collect();
            let mut payload = vec![0u8; 5];
            payload.extend_from_slice(&tokens);
            payload.extend_from_slice(&[0u8; 32]);

            for extra in [0usize, 16, 64, 127, 128] {
                let mut single = vec![0xA5u8; expected.len() + extra];
                dispatch!(Level::new(), simd => {
                    table.decode_u8_simd(simd, &tokens, &mut single);
                });
                assert_eq!(&single[..expected.len()], expected.as_slice());

                if extra >= 16 {
                    let mut ra = vec![0x5Au8; expected.len() + extra];
                    let rw =
                        table.decode_random_access_tokens::<false>(&payload, 5..5 + count, &mut ra);
                    assert_eq!(
                        (rw, &ra[..expected.len()]),
                        (expected.len(), expected.as_slice())
                    );
                }
            }
        }
    }

    #[test]
    fn decode_trusted_matches_decode_checked_u8_and_u12() {
        for (width, phrase_count) in [(SymbolWidth::U8, 40usize), (SymbolWidth::U12, 320usize)] {
            let phrases: Vec<Vec<u8>> = (0..phrase_count)
                .map(|i| {
                    (0..(i % 16) + 1)
                        .map(|j| b'a' + narrow::<u8, _>((i * 7 + j * 3) % 26))
                        .collect()
                })
                .collect();
            let cap = symbol_table_capacity(width, phrases.len());
            let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
            for (i, p) in phrases.iter().enumerate() {
                lens_pad[i] = narrow(p.len());
                table16[i][..p.len()].copy_from_slice(p);
            }
            let table = SymbolTable::new(width, lens_pad, table16, narrow(phrases.len()), 16);

            for count in [0usize, 1, 2, 3, 4, 5, 7, 8, 63, 64, 65, 67] {
                let codes: Vec<usize> = (0..count).map(|i| (i * 19 + 5) % phrases.len()).collect();
                let expected: Vec<u8> = codes
                    .iter()
                    .flat_map(|&c| phrases[c].iter().copied())
                    .collect();
                let compressed = match width {
                    SymbolWidth::U8 => codes.iter().map(|&c| narrow::<u8, _>(c)).collect(),
                    SymbolWidth::U12 => {
                        let mut bytes = Vec::with_capacity(count * 3 / 2 + 2);
                        let mut iter = codes.iter().copied();
                        while let Some(c0) = iter.next() {
                            if let Some(c1) = iter.next() {
                                bytes.push(narrow::<u8, _>(c0 & 0xFF));
                                bytes
                                    .push(narrow::<u8, _>(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)));
                                bytes.push(narrow::<u8, _>(c1 >> 4));
                            } else {
                                bytes.push(narrow::<u8, _>(c0 & 0xFF));
                                bytes.push(narrow::<u8, _>((c0 >> 8) & 0x0F));
                            }
                        }
                        bytes
                    }
                };

                let mut checked = vec![0x55u8; expected.len() + usize::from(PHRASE_LEN_MAX)];
                table
                    .decode_checked(&compressed, expected.len(), &mut checked)
                    .expect("decode_checked");
                assert_eq!(&checked[..expected.len()], expected.as_slice());

                let mut trusted = vec![0xAAu8; expected.len() + usize::from(PHRASE_LEN_MAX)];
                table
                    .decode_trusted(&compressed, expected.len(), &mut trusted)
                    .expect("decode_trusted");
                assert_eq!(&trusted[..expected.len()], expected.as_slice());
            }

            if width == SymbolWidth::U12 {
                let mut out = vec![0u8; 32];
                assert!(table.decode_trusted(&[0u8; 1], 1, &mut out).is_err());
                assert!(table.decode_trusted(&[0u8; 4], 2, &mut out).is_err());
            }
        }
    }
}
