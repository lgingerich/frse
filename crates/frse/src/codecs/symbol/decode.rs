//! Fixed-size 16B-stride `fearless_simd` and branchless random-access decoders for
//! `SymbolWidth::U8` and continuous bit-packed `SymbolWidth::U12`.
//!
//! # Trust requirement
//!
//! The fast decoders take codes straight from the payload: `U12` paths mask each code with
//! `& (N - 1)` so LLVM can drop table bounds checks, and `U8` codes index the 256-entry table
//! directly. Either is a no-op on valid streams, where every code is `< symbol_count`, and silent
//! repair (wrong bytes, no error) on any other. Every stream these decoders see is valid:
//! encoder output by construction (`SymbolEncoder::checked_code`), untrusted pages because
//! `FrsePage::open` validates every symbol stream (`SymbolTable::validate_tokens_u8` /
//! `validate_tokens_u12`, including embedded `WholeDictionary` `DICT_PAGE`s) before constructing
//! a page, and trusted loads (`FrsePage::open_trusted`) because the caller vouches for page
//! integrity (e.g. via storage or page-cache checksums). A new path that reads unvalidated
//! untrusted symbol payloads must validate them first.

use std::ops::Range;

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{PHRASE_LEN_MAX, SymbolTable, SymbolWidth, U12_META_LEN_SHIFT, u12_byte_offset};
use crate::config::RESIDUAL_PADDING_BYTES;
use crate::util::slop::{PreloadedPrefix, copy_simd_inline};
use crate::util::u64_to_usize;

// The `U12` fast paths read codes in 8-byte words; padding keeps a row's last word in the payload.
const _: () = assert!(RESIDUAL_PADDING_BYTES >= size_of::<u64>());

/// Mask applied to every phrase length before it advances an output offset. Lengths are at most
/// `PHRASE_LEN_MAX` (16), so the mask is a no-op on valid tables, but it lets LLVM prove each
/// advance is below 32: three advances plus a 16-byte store stay inside a 128-byte window
/// (`3 * 31 + 16 <= 128`), so the copies compile without bounds checks.
const PHRASE_LEN_BOUND_MASK: u8 = 31;
const _: () = assert!(PHRASE_LEN_MAX <= PHRASE_LEN_BOUND_MASK);

macro_rules! dispatch_bitpacked_width {
    ($width:expr, $w:ident => $call:expr) => {
        match $width {
            SymbolWidth::U9 => {
                const $w: usize = 9;
                $call
            }
            SymbolWidth::U10 => {
                const $w: usize = 10;
                $call
            }
            SymbolWidth::U11 => {
                const $w: usize = 11;
                $call
            }
            _ => unreachable!("dispatch_bitpacked_width only accepts U9..=U11"),
        }
    };
}

impl SymbolTable {
    /// Branchless single-row random-access decode of token range `tokens` directly into `target`
    /// with zero table bounds checks and zero parity branches.
    ///
    /// Uses 128B quads and 16B stores while `position + 16 <= target.len()`, switching to exact
    /// phrase copies only for the final `<= 15` bytes of an unpadded slice (when `target` carries
    /// `>= 16 B` of trailing slop, the exact tail is never entered). Tail padding (`+32B`) on
    /// `payload` is a performance hint (keeps final `U12` word loads on the fast path), not a
    /// safety requirement.
    #[inline]
    pub(crate) fn decode_random_access_tokens(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.body_count == 0 {
            return 0;
        }
        let (written_prefix, rest_tokens) =
            self.decode_prefix_long_token0(ScalarEmitter, payload, tokens, target);
        written_prefix
            + self.decode_stream(
                ScalarEmitter,
                payload,
                rest_tokens,
                &mut target[written_prefix..],
            )
    }

    /// If `tokens` begins with a token-0 `LongPrefix` (`code >= body_count`), copy it into
    /// `target` via `emitter` and return `(bytes_written, remaining_tokens)`.
    #[inline(always)]
    fn decode_prefix_long_token0<E: PhraseEmitter>(
        &self,
        emitter: E,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> (usize, Range<usize>) {
        if !self.has_long_prefixes() {
            return (0, tokens);
        }
        let tok0 = self.token_at(payload, tokens.start);
        let body_count = usize::from(self.body_count);
        if tok0 < body_count {
            return (0, tokens);
        }
        let prefix = self.long_prefix(tok0 - body_count);
        let take = prefix.len().min(target.len());
        emitter.copy_slice(&prefix[..take], &mut target[..take]);
        (take, tokens.start + 1..tokens.end)
    }

    /// Decode the first `target.len()` bytes of `tokens` directly into `target` (stopping as soon
    /// as `target` is full; caller must ensure the decoded bytes of `tokens` have length at
    /// least `target.len()` bytes). Used by `Delta16` backward-skip random access so reconstructing
    /// a `k`-byte prefix touches only the tokens covering those `k` bytes.
    #[inline]
    pub(crate) fn decode_prefix_exact(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || target.is_empty() || self.body_count == 0 {
            return 0;
        }
        let (written_prefix, rest_tokens) =
            self.decode_prefix_long_token0(ScalarEmitter, payload, tokens, target);
        let target_rest = &mut target[written_prefix..];
        if target_rest.is_empty() || rest_tokens.is_empty() {
            return written_prefix;
        }
        let body_written = match self.width {
            SymbolWidth::U8 => {
                let (table, lens) = self.tables_u8();
                decode_prefix_u8_body(&payload[rest_tokens], table, lens, target_rest)
            }
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                    decode_prefix_packed_body::<N, BYTES_LEN, OFF_MASK>(
                        self.width,
                        payload,
                        rest_tokens,
                        meta,
                        dict_bytes,
                        target_rest,
                    )
                })
            }
        };
        written_prefix + body_written
    }

    /// Width-hoisted `decode_head16` variant that reuses an already-decoded `first_tok` (`tokens.start`),
    /// avoiding per-row `SymbolWidth` dispatch and applying trusted-stream masks (`N - 1` and
    /// `OFF_MASK`) so inner table loads compile without bounds checks.
    #[inline(always)]
    pub(crate) fn decode_head16_from_first<const IS_U8: bool>(
        &self,
        payload: &[u8],
        first_tok: usize,
        rest_tokens: Range<usize>,
        want: usize,
        buf: &mut [u8; 32],
    ) {
        assert!(want <= 16, "decode_head16_from_first requires want <= 16");
        if want == 0 || self.body_count == 0 {
            return;
        }
        if IS_U8 {
            let (table, lens) = self.tables_u8();
            let mut pos = if self.has_long_prefixes() && first_tok >= usize::from(self.body_count) {
                let phrase = self.long_prefix(first_tok - usize::from(self.body_count));
                let take = phrase.len().min(want);
                buf[..take].copy_from_slice(&phrase[..take]);
                take
            } else {
                // Trusted-stream mask: a no-op on valid U8 codes (`0..256`).
                let code = first_tok & 0xFF;
                buf[..16].copy_from_slice(&table[code]);
                usize::from(lens[code])
            };
            if pos >= want || rest_tokens.is_empty() {
                return;
            }
            for &b in &payload[rest_tokens] {
                let code = usize::from(b);
                buf[pos..pos + 16].copy_from_slice(&table[code]);
                pos += usize::from(lens[code]);
                if pos >= want {
                    break;
                }
            }
        } else {
            dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                decode_head16_from_first_u12::<N, BYTES_LEN, OFF_MASK>(
                    self,
                    (meta, dict_bytes),
                    payload,
                    (first_tok, rest_tokens, want),
                    buf,
                );
            });
        }
    }
}

#[inline(always)]
fn decode_head16_from_first_u12<const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>(
    sym: &SymbolTable,
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    payload: &[u8],
    (first_tok, rest_tokens, want): (usize, Range<usize>, usize),
    buf: &mut [u8; 32],
) {
    // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
    let mask = N - 1;
    let mut pos = if sym.has_long_prefixes() && first_tok >= usize::from(sym.body_count) {
        let phrase = sym.long_prefix(first_tok - usize::from(sym.body_count));
        let take = phrase.len().min(want);
        buf[..take].copy_from_slice(&phrase[..take]);
        take
    } else {
        let m = meta[first_tok & mask];
        let off = (m as usize) & OFF_MASK;
        buf[..16].copy_from_slice(&dict_bytes[off..off + 16]);
        (m >> U12_META_LEN_SHIFT) as usize
    };
    if pos >= want || rest_tokens.is_empty() {
        return;
    }
    let mut ti = rest_tokens.start;
    while ti < rest_tokens.end {
        let code = read_packed_token(sym.width, payload, ti) & mask;
        let m = meta[code];
        let off = (m as usize) & OFF_MASK;
        buf[pos..pos + 16].copy_from_slice(&dict_bytes[off..off + 16]);
        pos += (m >> U12_META_LEN_SHIFT) as usize;
        ti += 1;
        if pos >= want {
            break;
        }
    }
}

#[inline]
fn decode_prefix_u8_body(
    compressed: &[u8],
    table: &[[u8; 16]; 256],
    lens: &[u8; 256],
    target: &mut [u8],
) -> usize {
    let mut token_index = 0usize;
    let mut position = 0usize;
    while token_index < compressed.len() && position + 16 <= target.len() {
        let code = usize::from(compressed[token_index]);
        target[position..position + 16].copy_from_slice(&table[code]);
        position += usize::from(lens[code]);
        token_index += 1;
    }
    while token_index < compressed.len() && position < target.len() {
        let code = usize::from(compressed[token_index]);
        let len = usize::from(lens[code]);
        let take = len.min(target.len() - position);
        target[position..position + take].copy_from_slice(&table[code][..take]);
        position += take;
        token_index += 1;
    }
    position
}

#[inline]
fn decode_prefix_packed_body<const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>(
    width: SymbolWidth,
    payload: &[u8],
    tokens: Range<usize>,
    meta: &[u32; N],
    dict_bytes: &[u8; BYTES_LEN],
    target: &mut [u8],
) -> usize {
    let mask = N - 1;
    let mut token_index = tokens.start;
    let token_end = tokens.end;
    let mut position = 0usize;
    while token_index < token_end && position + 16 <= target.len() {
        let code = read_packed_token(width, payload, token_index) & mask;
        let m = meta[code];
        let off = (m as usize) & OFF_MASK;
        target[position..position + 16].copy_from_slice(&dict_bytes[off..off + 16]);
        position += (m >> U12_META_LEN_SHIFT) as usize;
        token_index += 1;
    }
    while token_index < token_end && position < target.len() {
        let code = read_packed_token(width, payload, token_index) & mask;
        let m = meta[code];
        let off = (m as usize) & OFF_MASK;
        let len = (m >> U12_META_LEN_SHIFT) as usize;
        let take = len.min(target.len() - position);
        target[position..position + take].copy_from_slice(&dict_bytes[off..off + take]);
        position += take;
        token_index += 1;
    }
    position
}

impl SymbolTable {
    /// Decode a contiguous span of body-only tokens (`code < body_count`) from `payload` into
    /// `target` using 128B batched SIMD windows, falling back to 16B stores and then exact copies
    /// near the end.
    #[inline(never)]
    pub(crate) fn decode_tokens_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let _ = self.decode_stream(SimdEmitter(simd), payload, tokens, target);
            },
        );
    }

    /// Decode a contiguous span of tokens that may include self-delimiting token-0 `LongPrefix`
    /// codes (`code >= body_count`) from `payload` into `target` using SIMD 16B/128B fast paths
    /// without consulting per-row token counts.
    #[inline(never)]
    pub(crate) fn decode_tokens_long_prefix_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                if tokens.is_empty() || self.body_count == 0 {
                    return;
                }
                match self.width {
                    SymbolWidth::U8 => {
                        let (table, lens) = self.tables_u8();
                        decode_lp_tail_stream_u8(
                            simd,
                            LpTablesU8 {
                                sym: self,
                                table,
                                lens,
                            },
                            payload,
                            tokens,
                            target,
                        );
                    }
                    SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
                        dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                            let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                            let tables = LpTablesU12 {
                                sym: self,
                                meta,
                                dict_bytes,
                            };
                            decode_lp_tail_stream_packed::<S, N, BYTES_LEN, OFF_MASK>(
                                simd,
                                tables,
                                payload,
                                tokens,
                                target,
                            );
                        });
                    }
                    SymbolWidth::U12 => {
                        dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                            let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                            let tables = LpTablesU12 {
                                sym: self,
                                meta,
                                dict_bytes,
                            };
                            decode_lp_tail_stream_u12::<S, N, BYTES_LEN, OFF_MASK>(
                                simd,
                                tables,
                                payload,
                                tokens,
                                target,
                            );
                        });
                    }
                }
            },
        );
    }

    /// Decode one row's token range `tokens` from `payload` into `target` using SIMD, handling an
    /// optional token-0 `LongPrefix` when `self.has_long_prefixes()` is true.
    #[inline]
    pub(crate) fn decode_row_tokens_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        if tokens.is_empty() || self.body_count == 0 {
            return;
        }
        let emitter = SimdEmitter(simd);
        let (written_prefix, rest_tokens) =
            self.decode_prefix_long_token0(emitter, payload, tokens, target);
        let _ = self.decode_stream(emitter, payload, rest_tokens, &mut target[written_prefix..]);
    }

    /// Single-pass direct-to-output prefixed row decoder for `const_prefix`-framed rows with
    /// `LongPrefix`es or longer average bodies (`> 256 B`), hoisting `SymbolWidth`, `U12` tier,
    /// `len_max <= 8`, and `has_long_prefixes` once across the entire range.
    #[inline]
    pub(crate) fn decode_prefixed_direct_simd<S: Simd>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        (output, row_offsets): (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        if self.has_long_prefixes() {
            self.decode_prefixed_direct_dispatch::<S, true>(
                simd,
                (payload, cp),
                (output, row_offsets),
                next_group,
            );
        } else {
            self.decode_prefixed_direct_dispatch::<S, false>(
                simd,
                (payload, cp),
                (output, row_offsets),
                next_group,
            );
        }
    }

    #[inline]
    fn decode_prefixed_direct_dispatch<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        out: (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        let emitter = SimdEmitter(simd);
        match self.width {
            SymbolWidth::U8 => {
                if self.len_max <= 8 {
                    self.decode_prefixed_direct_inner::<S, HAS_LP>(
                        simd,
                        (payload, cp),
                        out,
                        next_group,
                        #[inline(always)]
                        |toks, dst| {
                            let _ = self.decode_u8_stream_store(U8Store64, &payload[toks], dst);
                        },
                    );
                } else {
                    self.decode_prefixed_direct_inner::<S, HAS_LP>(
                        simd,
                        (payload, cp),
                        out,
                        next_group,
                        #[inline(always)]
                        |toks, dst| {
                            let _ = self.decode_u8_stream_store(
                                emitter.u8_store_128(),
                                &payload[toks],
                                dst,
                            );
                        },
                    );
                }
            }
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
                self.decode_prefixed_direct_inner::<S, HAS_LP>(
                    simd,
                    (payload, cp),
                    out,
                    next_group,
                    #[inline(always)]
                    |toks, dst| {
                        let _ = self.decode_stream(SimdEmitter(simd), payload, toks, dst);
                    },
                );
            }
            SymbolWidth::U12 => self.decode_prefixed_direct_u12::<S, HAS_LP>(
                simd,
                emitter,
                (payload, cp),
                out,
                next_group,
            ),
        }
    }

    #[inline(always)]
    fn decode_prefixed_direct_u12<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        emitter: SimdEmitter<S>,
        (payload, cp): (&[u8], &[u8]),
        out: (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
            if self.len_max <= 8 {
                self.decode_prefixed_direct_inner::<S, HAS_LP>(
                    simd,
                    (payload, cp),
                    out,
                    next_group,
                    #[inline(always)]
                    |toks, dst| {
                        let _ = self.decode_u12_stream_store::<N, BYTES_LEN, OFF_MASK, _>(
                            U12Store64, payload, toks, dst,
                        );
                    },
                );
            } else {
                self.decode_prefixed_direct_inner::<S, HAS_LP>(
                    simd,
                    (payload, cp),
                    out,
                    next_group,
                    #[inline(always)]
                    |toks, dst| {
                        let _ = self.decode_u12_stream_store::<N, BYTES_LEN, OFF_MASK, _>(
                            emitter.u12_store_128(),
                            payload,
                            toks,
                            dst,
                        );
                    },
                );
            }
        });
    }

    #[inline(never)]
    fn decode_prefixed_direct_inner<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        (output, row_offsets): (&mut [u8], &[u32]),
        mut next_group: impl FnMut(&mut [usize; 65]) -> usize,
        mut decode_body: impl FnMut(Range<usize>, &mut [u8]),
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let emitter = SimdEmitter(simd);
                let cp_vecs = PreloadedPrefix::new(simd, cp);
                let mut tok_offs = [0usize; 65];
                let mut out_idx = 0usize;
                while let count = next_group(&mut tok_offs)
                    && count > 0
                {
                    for idx in 0..count {
                        let row_start = row_offsets[out_idx] as usize;
                        let row_end = row_offsets[out_idx + 1] as usize;
                        out_idx += 1;
                        if row_end <= row_start {
                            continue;
                        }
                        cp_vecs.write(simd, cp, output, row_start);
                        let body_start = row_start + cp.len();
                        if row_end <= body_start || self.body_count == 0 {
                            continue;
                        }
                        let toks = tok_offs[idx]..tok_offs[idx + 1];
                        if toks.is_empty() {
                            continue;
                        }
                        let (lp_written, rest_tokens) = if HAS_LP {
                            self.decode_prefix_long_token0(
                                emitter,
                                payload,
                                toks,
                                &mut output[body_start..row_end],
                            )
                        } else {
                            (0, toks)
                        };
                        if rest_tokens.is_empty() {
                            continue;
                        }
                        decode_body(rest_tokens, &mut output[body_start + lp_written..]);
                    }
                }
            },
        );
    }

    /// Read a single token code (`U8`..`U12`) at `token_index` from `payload`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn token_at(&self, payload: &[u8], token_index: usize) -> usize {
        read_packed_token(self.width, payload, token_index)
    }

    /// Unified single-stream decoder across `U8`..`U12` tiers, parameterized over scalar vs.
    /// SIMD 16-byte phrase emission (`E`).
    #[inline]
    fn decode_stream<E: PhraseEmitter>(
        &self,
        emitter: E,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.body_count == 0 {
            return 0;
        }
        match self.width {
            SymbolWidth::U8 => self.decode_u8_stream(emitter, &payload[tokens], target),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
                dispatch_bitpacked_width!(self.width, W => {
                    dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                        self.decode_bitpacked_stream_tier::<W, N, BYTES_LEN, OFF_MASK, _>(
                            emitter, payload, tokens, target,
                        )
                    })
                })
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    self.decode_u12_stream_tier::<N, BYTES_LEN, OFF_MASK, _>(
                        emitter, payload, tokens, target,
                    )
                })
            }
        }
    }

    /// Unified single-stream `U8` decoder (4-token 128B quads, 1-token 8B/16B stores, and exact
    /// tail copies only when fewer than `W::WIDTH` bytes remain in `target`).
    #[inline(always)]
    fn decode_u8_stream<E: PhraseEmitter>(
        &self,
        emitter: E,
        compressed: &[u8],
        target: &mut [u8],
    ) -> usize {
        if compressed.is_empty() || self.body_count == 0 {
            return 0;
        }
        if self.len_max <= 8 {
            self.decode_u8_stream_store(U8Store64, compressed, target)
        } else {
            self.decode_u8_stream_store(emitter.u8_store_128(), compressed, target)
        }
    }

    #[inline(always)]
    fn decode_u8_stream_store<W: U8WindowStore>(
        &self,
        store: W,
        compressed: &[u8],
        target: &mut [u8],
    ) -> usize {
        let (table, lens) = self.tables_u8();
        let mut token_index = 0usize;
        let mut position = 0usize;
        while let Some(chunk) = compressed
            .get(token_index..)
            .and_then(|slice| slice.first_chunk::<4>())
            && let Some(window) = target
                .get_mut(position..)
                .and_then(|slice| slice.first_chunk_mut::<128>())
        {
            position += emit_quad_u8(store, unpack_u8_quad(*chunk), table, lens, window);
            token_index += 4;
        }
        while token_index < compressed.len() && position + W::WIDTH <= target.len() {
            let code = usize::from(compressed[token_index]);
            store.copy_phrase(&table[code], &mut target[position..position + W::WIDTH]);
            position += usize::from(lens[code]);
            token_index += 1;
        }
        for &code in &compressed[token_index..] {
            let phrase = self.phrase(usize::from(code));
            target[position..position + phrase.len()].copy_from_slice(phrase);
            position += phrase.len();
        }
        position
    }

    /// Unified single-stream `U12` decoder for tier capacity `N` using packed `u12_meta` +
    /// `u12_bytes` (4-token 128B quads, 1-token 8B/16B stores, and exact tail copies only when
    /// fewer than `W::WIDTH` bytes remain in `target`).
    #[inline(always)]
    fn decode_u12_stream_tier<
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
        E: PhraseEmitter,
    >(
        &self,
        emitter: E,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if self.len_max <= 8 {
            self.decode_u12_stream_store::<N, BYTES_LEN, OFF_MASK, _>(
                U12Store64, payload, tokens, target,
            )
        } else {
            self.decode_u12_stream_store::<N, BYTES_LEN, OFF_MASK, _>(
                emitter.u12_store_128(),
                payload,
                tokens,
                target,
            )
        }
    }

    #[inline(always)]
    fn decode_u12_stream_store<
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
        W: U12WindowStore,
    >(
        &self,
        store: W,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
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
            position += emit_quad_u12::<N, BYTES_LEN, OFF_MASK, W>(
                store,
                unpack_u12_quad::<N>(*chunk, bit_shift),
                meta,
                dict_bytes,
                window,
            );
            byte_offset += 6;
            token_index += 4;
        }
        while token_index < token_end && position + W::WIDTH <= target.len() {
            let code = read_u12_token(payload, token_index) & mask;
            let m = meta[code];
            let off = (m as usize) & OFF_MASK;
            store.copy_phrase(dict_bytes, off, &mut target[position..position + W::WIDTH]);
            position += (m >> U12_META_LEN_SHIFT) as usize;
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

    /// 4-way quarter-chunk interleaved zero-bounds-check `fearless_simd` decoder for `U8` and
    /// `U12` body-only streams (`!self.has_long_prefixes()`).
    #[inline]
    pub(crate) fn decode_four_quarter<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        quarters: [(Range<usize>, &mut [u8]); 4],
    ) {
        assert!(
            !self.has_long_prefixes(),
            "decode_four_quarter requires a body-only SymbolTable without LongPrefix tokens"
        );
        assert!(
            quarters.iter().all(|(t, _)| t.start <= t.end),
            "decode_four_quarter requires non-inverted token ranges"
        );
        if self.body_count == 0 || quarters.iter().all(|(t, _)| t.is_empty()) {
            return;
        }
        match self.width {
            SymbolWidth::U8 => self.decode_four_quarter_u8(simd, payload, quarters),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
                dispatch_bitpacked_width!(self.width, W => {
                    dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                        self.decode_four_quarter_bitpacked_tier::<S, W, N, BYTES_LEN, OFF_MASK>(
                            simd, payload, quarters,
                        )
                    });
                });
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    self.decode_four_quarter_u12_tier::<S, N, BYTES_LEN, OFF_MASK>(
                        simd, payload, quarters,
                    )
                });
            }
        }
    }

    #[inline(never)]
    fn decode_four_quarter_u8<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        [(t0, o0), (t1, o1), (t2, o2), (t3, o3)]: [(Range<usize>, &mut [u8]); 4],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let (table, lens) = self.tables_u8();
                let max_quads = ((t0.end - t0.start) / 4)
                    .min((t1.end - t1.start) / 4)
                    .min((t2.end - t2.start) / 4)
                    .min((t3.end - t3.start) / 4);
                let starts = [t0.start, t1.start, t2.start, t3.start];
                let outs = [&mut *o0, &mut *o1, &mut *o2, &mut *o3];
                let (decoded_tokens, [off0, off1, off2, off3]) = if self.len_max <= 8 {
                    decode_four_quarter_u8_body_quads(
                        U8Store64,
                        (table, lens),
                        payload,
                        (starts, max_quads),
                        outs,
                    )
                } else {
                    decode_four_quarter_u8_body_quads(
                        U8Store128(simd),
                        (table, lens),
                        payload,
                        (starts, max_quads),
                        outs,
                    )
                };
                for (tokens, out, off) in [
                    (t0, o0, off0),
                    (t1, o1, off1),
                    (t2, o2, off2),
                    (t3, o3, off3),
                ] {
                    let tail = tokens.start + decoded_tokens..tokens.end;
                    let _ =
                        self.decode_u8_stream(SimdEmitter(simd), &payload[tail], &mut out[off..]);
                }
            },
        );
    }

    #[inline(never)]
    fn decode_bitpacked_stream_tier<
        const W: usize,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
        E: PhraseEmitter,
    >(
        &self,
        emitter: E,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if self.len_max <= 8 {
            self.decode_bitpacked_stream_store::<W, N, BYTES_LEN, OFF_MASK, _>(
                U12Store64, payload, tokens, target,
            )
        } else {
            self.decode_bitpacked_stream_store::<W, N, BYTES_LEN, OFF_MASK, _>(
                emitter.u12_store_128(),
                payload,
                tokens,
                target,
            )
        }
    }

    #[inline(always)]
    fn decode_bitpacked_stream_store<
        const W: usize,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
        S: U12WindowStore,
    >(
        &self,
        store: S,
        payload: &[u8],
        tokens: Range<usize>,
        mut target: &mut [u8],
    ) -> usize {
        let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
        let orig_len = target.len();
        let avail_quads = bitpacked_avail_quads::<W>(payload.len(), tokens.start, tokens.end);
        let mut ti = tokens.start;
        let quad_end = tokens.start + avail_quads * 4;
        while ti < quad_end {
            let Some(window) = target.first_chunk_mut::<128>() else {
                break;
            };
            let codes = unpack_bitpacked_quad::<W, N>(payload, ti);
            let adv =
                emit_quad_u12::<N, BYTES_LEN, OFF_MASK, S>(store, codes, meta, dict_bytes, window);
            target = &mut target[adv..];
            ti += 4;
        }
        let mask = N - 1;
        while ti < tokens.end {
            let code = read_bitpacked_token::<W>(payload, ti) & mask;
            let m = meta[code];
            let off = (m as usize) & OFF_MASK;
            let len = (m >> U12_META_LEN_SHIFT) as usize;
            if target.len() >= 16 {
                target[..16].copy_from_slice(&dict_bytes[off..off + 16]);
            } else {
                target[..len].copy_from_slice(&dict_bytes[off..off + len]);
            }
            target = &mut target[len..];
            ti += 1;
        }
        orig_len - target.len()
    }

    #[inline(never)]
    fn decode_two_half_bitpacked_tier<
        S: Simd,
        const W: usize,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
    >(
        &self,
        simd: S,
        payload: &[u8],
        [(t0, o0), (t1, o1)]: [(Range<usize>, &mut [u8]); 2],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                let max_quads = bitpacked_avail_quads::<W>(payload.len(), t0.start, t0.end)
                    .min(bitpacked_avail_quads::<W>(payload.len(), t1.start, t1.end));
                let (decoded_tokens, [off0, off1]) = if self.len_max <= 8 {
                    decode_two_half_bitpacked_body_quads::<W, N, BYTES_LEN, OFF_MASK, _>(
                        U12Store64,
                        (meta, dict_bytes),
                        payload,
                        ([t0.start, t1.start], max_quads),
                        [&mut *o0, &mut *o1],
                    )
                } else {
                    decode_two_half_bitpacked_body_quads::<W, N, BYTES_LEN, OFF_MASK, _>(
                        U12Store128(simd),
                        (meta, dict_bytes),
                        payload,
                        ([t0.start, t1.start], max_quads),
                        [&mut *o0, &mut *o1],
                    )
                };
                for (tokens, out, off) in [(t0, o0, off0), (t1, o1, off1)] {
                    let tail = tokens.start + decoded_tokens..tokens.end;
                    let _ = self.decode_bitpacked_stream_tier::<W, N, BYTES_LEN, OFF_MASK, _>(
                        SimdEmitter(simd),
                        payload,
                        tail,
                        &mut out[off..],
                    );
                }
            },
        );
    }

    #[inline(never)]
    fn decode_four_quarter_bitpacked_tier<
        S: Simd,
        const W: usize,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
    >(
        &self,
        simd: S,
        payload: &[u8],
        [(t0, o0), (t1, o1), (t2, o2), (t3, o3)]: [(Range<usize>, &mut [u8]); 4],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                let max_quads = bitpacked_avail_quads::<W>(payload.len(), t0.start, t0.end)
                    .min(bitpacked_avail_quads::<W>(payload.len(), t1.start, t1.end))
                    .min(bitpacked_avail_quads::<W>(payload.len(), t2.start, t2.end))
                    .min(bitpacked_avail_quads::<W>(payload.len(), t3.start, t3.end));
                let starts = [t0.start, t1.start, t2.start, t3.start];
                let outs = [&mut *o0, &mut *o1, &mut *o2, &mut *o3];
                let (decoded_tokens, [off0, off1, off2, off3]) = if self.len_max <= 8 {
                    decode_four_quarter_bitpacked_body_quads::<W, N, BYTES_LEN, OFF_MASK, _>(
                        U12Store64,
                        (meta, dict_bytes),
                        payload,
                        (starts, max_quads),
                        outs,
                    )
                } else {
                    decode_four_quarter_bitpacked_body_quads::<W, N, BYTES_LEN, OFF_MASK, _>(
                        U12Store128(simd),
                        (meta, dict_bytes),
                        payload,
                        (starts, max_quads),
                        outs,
                    )
                };
                for (tokens, out, off) in [
                    (t0, o0, off0),
                    (t1, o1, off1),
                    (t2, o2, off2),
                    (t3, o3, off3),
                ] {
                    let tail = tokens.start + decoded_tokens..tokens.end;
                    let _ = self.decode_bitpacked_stream_tier::<W, N, BYTES_LEN, OFF_MASK, _>(
                        SimdEmitter(simd),
                        payload,
                        tail,
                        &mut out[off..],
                    );
                }
            },
        );
    }

    #[inline(never)]
    fn decode_four_quarter_u12_tier<
        S: Simd,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
    >(
        &self,
        simd: S,
        payload: &[u8],
        mut quarters: [(Range<usize>, &mut [u8]); 4],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
                for (tokens, out) in &mut quarters {
                    peel_odd_u12_start::<S, N, BYTES_LEN, OFF_MASK>(
                        simd,
                        (meta, dict_bytes),
                        payload,
                        tokens,
                        out,
                    );
                }
                let [(t0, o0), (t1, o1), (t2, o2), (t3, o3)] = quarters;
                let max_quads = u12_avail_quads(payload.len(), t0.start, t0.end)
                    .min(u12_avail_quads(payload.len(), t1.start, t1.end))
                    .min(u12_avail_quads(payload.len(), t2.start, t2.end))
                    .min(u12_avail_quads(payload.len(), t3.start, t3.end));
                let byte_starts = [
                    u12_byte_offset(t0.start),
                    u12_byte_offset(t1.start),
                    u12_byte_offset(t2.start),
                    u12_byte_offset(t3.start),
                ];
                let outs = [&mut *o0, &mut *o1, &mut *o2, &mut *o3];
                let (decoded_tokens, [off0, off1, off2, off3]) = if self.len_max <= 8 {
                    decode_four_quarter_u12_body_quads::<N, BYTES_LEN, OFF_MASK, _>(
                        U12Store64,
                        (meta, dict_bytes),
                        payload,
                        (byte_starts, max_quads),
                        outs,
                    )
                } else {
                    decode_four_quarter_u12_body_quads::<N, BYTES_LEN, OFF_MASK, _>(
                        U12Store128(simd),
                        (meta, dict_bytes),
                        payload,
                        (byte_starts, max_quads),
                        outs,
                    )
                };
                for (tokens, out, off) in [
                    (t0, o0, off0),
                    (t1, o1, off1),
                    (t2, o2, off2),
                    (t3, o3, off3),
                ] {
                    let tail = tokens.start + decoded_tokens..tokens.end;
                    assert!(
                        tail.is_empty() || (tail.start & 1) == 0,
                        "peeled U12 quarters plus whole 4-token quads leave even tail starts"
                    );
                    let _ = self.decode_u12_stream_tier::<N, BYTES_LEN, OFF_MASK, _>(
                        SimdEmitter(simd),
                        payload,
                        tail,
                        &mut out[off..],
                    );
                }
            },
        );
    }

    /// 2-half interleaved zero-bounds-check `fearless_simd` decoder for `U8` and `U12` body-only
    /// streams (`!self.has_long_prefixes()`).
    #[inline]
    pub(crate) fn decode_two_half<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        halves: [(Range<usize>, &mut [u8]); 2],
    ) {
        assert!(
            !self.has_long_prefixes(),
            "decode_two_half requires a body-only SymbolTable without LongPrefix tokens"
        );
        self.decode_two_half_impl::<S, false>(simd, payload, halves);
    }

    /// 2-half batched `fearless_simd` decoder for `U8` and `U12` streams carrying self-delimiting
    /// token-0 `LongPrefix` codes (`code >= body_count`) without consulting per-row token counts.
    #[inline]
    pub(crate) fn decode_two_half_long_prefix<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        halves: [(Range<usize>, &mut [u8]); 2],
    ) {
        self.decode_two_half_impl::<S, true>(simd, payload, halves);
    }

    #[inline]
    fn decode_two_half_impl<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        payload: &[u8],
        halves: [(Range<usize>, &mut [u8]); 2],
    ) {
        assert!(
            halves[0].0.start <= halves[0].0.end && halves[1].0.start <= halves[1].0.end,
            "decode_two_half requires non-inverted token ranges"
        );
        if self.body_count == 0 || halves.iter().all(|(tokens, _)| tokens.is_empty()) {
            return;
        }
        match self.width {
            SymbolWidth::U8 => self.decode_two_half_u8::<S, HAS_LP>(simd, payload, halves),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
                if HAS_LP {
                    for (tokens, out) in halves {
                        self.decode_tokens_long_prefix_simd(simd, payload, tokens, out);
                    }
                } else {
                    dispatch_bitpacked_width!(self.width, W => {
                        dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                            self.decode_two_half_bitpacked_tier::<S, W, N, BYTES_LEN, OFF_MASK>(
                                simd, payload, halves,
                            )
                        });
                    });
                }
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    self.decode_two_half_u12_tier::<S, N, BYTES_LEN, OFF_MASK, HAS_LP>(
                        simd, payload, halves,
                    )
                });
            }
        }
    }

    #[inline(never)]
    fn decode_two_half_u8<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        payload: &[u8],
        [(tokens0, out0), (tokens1, out1)]: [(Range<usize>, &mut [u8]); 2],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let (table, lens) = self.tables_u8();
                if HAS_LP {
                    let tables = LpTablesU8 {
                        sym: self,
                        table,
                        lens,
                    };
                    let ([tok0, tok1], [off0, off1]) = decode_two_half_u8_lp_quads(
                        simd,
                        tables,
                        payload,
                        [tokens0.clone(), tokens1.clone()],
                        [&mut *out0, &mut *out1],
                    );
                    decode_lp_tail_stream_u8(
                        simd,
                        tables,
                        payload,
                        tok0..tokens0.end,
                        &mut out0[off0..],
                    );
                    decode_lp_tail_stream_u8(
                        simd,
                        tables,
                        payload,
                        tok1..tokens1.end,
                        &mut out1[off1..],
                    );
                    return;
                }
                let max_quads =
                    ((tokens0.end - tokens0.start) / 4).min((tokens1.end - tokens1.start) / 4);
                let starts = [tokens0.start, tokens1.start];
                let outs = [&mut *out0, &mut *out1];
                let (decoded_tokens, [off0, off1]) = if self.len_max <= 8 {
                    decode_two_half_u8_body_quads(
                        U8Store64,
                        (table, lens),
                        payload,
                        (starts, max_quads),
                        outs,
                    )
                } else {
                    decode_two_half_u8_body_quads(
                        U8Store128(simd),
                        (table, lens),
                        payload,
                        (starts, max_quads),
                        outs,
                    )
                };

                for (tokens, out, off) in [(tokens0, out0, off0), (tokens1, out1, off1)] {
                    let tail = tokens.start + decoded_tokens..tokens.end;
                    let _ =
                        self.decode_u8_stream(SimdEmitter(simd), &payload[tail], &mut out[off..]);
                }
            },
        );
    }

    #[inline(never)]
    fn decode_two_half_u12_tier<
        S: Simd,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
        const HAS_LP: bool,
    >(
        &self,
        simd: S,
        payload: &[u8],
        halves: [(Range<usize>, &mut [u8]); 2],
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                self.decode_two_half_u12_tier_body::<S, N, BYTES_LEN, OFF_MASK, HAS_LP>(
                    simd, payload, halves,
                );
            },
        );
    }

    #[inline(always)]
    fn decode_two_half_u12_lp_tier_body<
        S: Simd,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
    >(
        &self,
        simd: S,
        payload: &[u8],
        [(tokens0, out0), (tokens1, out1)]: [(Range<usize>, &mut [u8]); 2],
    ) {
        let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
        let tables = LpTablesU12 {
            sym: self,
            meta,
            dict_bytes,
        };
        let ([tok0, tok1], [off0, off1]) = decode_two_half_u12_lp_quads::<S, N, BYTES_LEN, OFF_MASK>(
            simd,
            tables,
            payload,
            [tokens0.clone(), tokens1.clone()],
            [&mut *out0, &mut *out1],
        );
        decode_lp_tail_stream_u12::<S, N, BYTES_LEN, OFF_MASK>(
            simd,
            tables,
            payload,
            tok0..tokens0.end,
            &mut out0[off0..],
        );
        decode_lp_tail_stream_u12::<S, N, BYTES_LEN, OFF_MASK>(
            simd,
            tables,
            payload,
            tok1..tokens1.end,
            &mut out1[off1..],
        );
    }

    #[inline(always)]
    fn decode_two_half_u12_tier_body<
        S: Simd,
        const N: usize,
        const BYTES_LEN: usize,
        const OFF_MASK: usize,
        const HAS_LP: bool,
    >(
        &self,
        simd: S,
        payload: &[u8],
        mut halves: [(Range<usize>, &mut [u8]); 2],
    ) {
        if HAS_LP {
            self.decode_two_half_u12_lp_tier_body::<S, N, BYTES_LEN, OFF_MASK>(
                simd, payload, halves,
            );
            return;
        }
        let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
        // Peel 0 or 1 odd-indexed start token per half so both streams enter the 2-half
        // hot loop even-aligned (`bit_shift == 0` compile-time constant), eliminating runtime
        // `>> bit_shift` and freeing live shift registers.
        for (tokens, out) in &mut halves {
            peel_odd_u12_start::<S, N, BYTES_LEN, OFF_MASK>(
                simd,
                (meta, dict_bytes),
                payload,
                tokens,
                out,
            );
        }
        let [(tokens0, out0), (tokens1, out1)] = halves;
        let max_quads = u12_avail_quads(payload.len(), tokens0.start, tokens0.end)
            .min(u12_avail_quads(payload.len(), tokens1.start, tokens1.end));
        let byte_starts = [
            u12_byte_offset(tokens0.start),
            u12_byte_offset(tokens1.start),
        ];
        let outs = [&mut *out0, &mut *out1];
        let (decoded_tokens, [off0, off1]) = if self.len_max <= 8 {
            decode_two_half_u12_body_quads::<N, BYTES_LEN, OFF_MASK, _>(
                U12Store64,
                (meta, dict_bytes),
                payload,
                (byte_starts, max_quads),
                outs,
            )
        } else {
            decode_two_half_u12_body_quads::<N, BYTES_LEN, OFF_MASK, _>(
                U12Store128(simd),
                (meta, dict_bytes),
                payload,
                (byte_starts, max_quads),
                outs,
            )
        };

        for (tokens, out, off) in [(tokens0, out0, off0), (tokens1, out1, off1)] {
            let tail = tokens.start + decoded_tokens..tokens.end;
            assert!(
                tail.is_empty() || (tail.start & 1) == 0,
                "peeled U12 halves plus whole 4-token quads leave even tail starts"
            );
            let _ = self.decode_u12_stream_tier::<N, BYTES_LEN, OFF_MASK, _>(
                SimdEmitter(simd),
                payload,
                tail,
                &mut out[off..],
            );
        }
    }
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
/// (`N` in `{1024, 4096}`), shifted by `bit_shift` (`0` for even start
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

/// Number of whole 4-token `U12` quads in `tok_start..tok_end` whose 8-byte little-endian loads
/// stay strictly inside `0..payload_len` (`byte_start + k * 6 + 8 <= payload_len`).
#[inline(always)]
fn u12_avail_quads(payload_len: usize, tok_start: usize, tok_end: usize) -> usize {
    if tok_end <= tok_start {
        return 0;
    }
    let q = (tok_end - tok_start) / 4;
    let byte_start = u12_byte_offset(tok_start);
    if payload_len < byte_start + 8 {
        return 0;
    }
    q.min((payload_len - byte_start - 2) / 6)
}

/// 16-byte phrase store strategy for single-stream symbol decoding: scalar slice copies
/// (`ScalarEmitter`) or `u8x16` SIMD stores (`SimdEmitter`).
trait PhraseEmitter: Copy {
    type U8Store128: U8WindowStore;
    type U12Store128: U12WindowStore;

    fn u8_store_128(self) -> Self::U8Store128;
    fn u12_store_128(self) -> Self::U12Store128;
    fn copy_slice(self, src: &[u8], dst: &mut [u8]);
}

#[derive(Clone, Copy)]
struct ScalarEmitter;

impl PhraseEmitter for ScalarEmitter {
    type U8Store128 = U8StoreScalar128;
    type U12Store128 = U12StoreScalar128;

    #[inline(always)]
    fn u8_store_128(self) -> Self::U8Store128 {
        U8StoreScalar128
    }

    #[inline(always)]
    fn u12_store_128(self) -> Self::U12Store128 {
        U12StoreScalar128
    }

    #[inline(always)]
    fn copy_slice(self, src: &[u8], dst: &mut [u8]) {
        dst.copy_from_slice(src);
    }
}

#[derive(Clone, Copy)]
struct SimdEmitter<S: Simd>(S);

impl<S: Simd> PhraseEmitter for SimdEmitter<S> {
    type U8Store128 = U8Store128<S>;
    type U12Store128 = U12Store128<S>;

    #[inline(always)]
    fn u8_store_128(self) -> Self::U8Store128 {
        U8Store128(self.0)
    }

    #[inline(always)]
    fn u12_store_128(self) -> Self::U12Store128 {
        U12Store128(self.0)
    }

    #[inline(always)]
    fn copy_slice(self, src: &[u8], dst: &mut [u8]) {
        copy_simd_inline(self.0, src, dst);
    }
}

/// Store strategy for `U8` 128-byte windows and single-stream decoding:
/// 8-byte GPR copies when `len_max <= 8` (`U8Store64`), 16-byte `u8x16` SIMD stores
/// (`U8Store128`), or scalar 16-byte copies (`U8StoreScalar128`).
trait U8WindowStore: Copy {
    const WIDTH: usize;
    fn copy_phrase(self, entry: &[u8; 16], dst: &mut [u8]);
}

#[derive(Clone, Copy)]
struct U8Store64;

impl U8WindowStore for U8Store64 {
    const WIDTH: usize = 8;

    #[inline(always)]
    fn copy_phrase(self, entry: &[u8; 16], dst: &mut [u8]) {
        dst[..8].copy_from_slice(&entry[..8]);
    }
}

#[derive(Clone, Copy)]
struct U8Store128<S: Simd>(S);

impl<S: Simd> U8WindowStore for U8Store128<S> {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_phrase(self, entry: &[u8; 16], dst: &mut [u8]) {
        u8x16::from_slice(self.0, entry).store_slice(&mut dst[..16]);
    }
}

#[derive(Clone, Copy)]
struct U8StoreScalar128;

impl U8WindowStore for U8StoreScalar128 {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_phrase(self, entry: &[u8; 16], dst: &mut [u8]) {
        dst[..16].copy_from_slice(entry);
    }
}

/// Store strategy for packed `U12` 128-byte windows and single-stream decoding:
/// 8-byte GPR loads/stores when `len_max <= 8` (`U12Store64`), 16-byte `u8x16` SIMD stores
/// (`U12Store128`), or scalar 16-byte copies (`U12StoreScalar128`).
trait U12WindowStore: Copy {
    const WIDTH: usize;
    fn copy_phrase<const BYTES_LEN: usize>(
        self,
        dict_bytes: &[u8; BYTES_LEN],
        off: usize,
        dst: &mut [u8],
    );
}

#[derive(Clone, Copy)]
struct U12Store64;

impl U12WindowStore for U12Store64 {
    const WIDTH: usize = 8;

    #[inline(always)]
    fn copy_phrase<const BYTES_LEN: usize>(
        self,
        dict_bytes: &[u8; BYTES_LEN],
        off: usize,
        dst: &mut [u8],
    ) {
        dst[..8].copy_from_slice(&dict_bytes[off..off + 8]);
    }
}

#[derive(Clone, Copy)]
struct U12Store128<S: Simd>(S);

impl<S: Simd> U12WindowStore for U12Store128<S> {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_phrase<const BYTES_LEN: usize>(
        self,
        dict_bytes: &[u8; BYTES_LEN],
        off: usize,
        dst: &mut [u8],
    ) {
        u8x16::from_slice(self.0, &dict_bytes[off..off + 16]).store_slice(&mut dst[..16]);
    }
}

#[derive(Clone, Copy)]
struct U12StoreScalar128;

impl U12WindowStore for U12StoreScalar128 {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_phrase<const BYTES_LEN: usize>(
        self,
        dict_bytes: &[u8; BYTES_LEN],
        off: usize,
        dst: &mut [u8],
    ) {
        dst[..16].copy_from_slice(&dict_bytes[off..off + 16]);
    }
}

/// Emit 4 `U8` phrases into a proven 128B output window (zero bounds checks).
#[inline(always)]
fn emit_quad_u8<W: U8WindowStore>(
    store: W,
    codes: [usize; 4],
    table: &[[u8; 16]; 256],
    lens: &[u8; 256],
    window: &mut [u8; 128],
) -> usize {
    store.copy_phrase(&table[codes[0]], &mut window[0..W::WIDTH]);
    let mut off = usize::from(lens[codes[0]] & PHRASE_LEN_BOUND_MASK);
    store.copy_phrase(&table[codes[1]], &mut window[off..off + W::WIDTH]);
    off += usize::from(lens[codes[1]] & PHRASE_LEN_BOUND_MASK);
    store.copy_phrase(&table[codes[2]], &mut window[off..off + W::WIDTH]);
    off += usize::from(lens[codes[2]] & PHRASE_LEN_BOUND_MASK);
    store.copy_phrase(&table[codes[3]], &mut window[off..off + W::WIDTH]);
    off + usize::from(lens[codes[3]] & PHRASE_LEN_BOUND_MASK)
}

/// Emit 4 packed `U12` phrases into a proven 128B output window (zero bounds checks).
#[inline(always)]
fn emit_quad_u12<
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
    W: U12WindowStore,
>(
    store: W,
    codes: [usize; 4],
    meta: &[u32; N],
    dict_bytes: &[u8; BYTES_LEN],
    window: &mut [u8; 128],
) -> usize {
    let m0 = meta[codes[0]];
    store.copy_phrase(
        dict_bytes,
        (m0 as usize) & OFF_MASK,
        &mut window[0..W::WIDTH],
    );
    let mut off = (m0 >> U12_META_LEN_SHIFT) as usize;

    let m1 = meta[codes[1]];
    store.copy_phrase(
        dict_bytes,
        (m1 as usize) & OFF_MASK,
        &mut window[off..off + W::WIDTH],
    );
    off += (m1 >> U12_META_LEN_SHIFT) as usize;

    let m2 = meta[codes[2]];
    store.copy_phrase(
        dict_bytes,
        (m2 as usize) & OFF_MASK,
        &mut window[off..off + W::WIDTH],
    );
    off += (m2 >> U12_META_LEN_SHIFT) as usize;

    let m3 = meta[codes[3]];
    store.copy_phrase(
        dict_bytes,
        (m3 as usize) & OFF_MASK,
        &mut window[off..off + W::WIDTH],
    );
    off + ((m3 >> U12_META_LEN_SHIFT) as usize)
}

/// Emit 4 `U8` phrases per half across two disjoint 128B windows, interleaving `k = 0..4`
/// across both halves for 2-way ILP with 0 register spills on ARM64 and x86_64.
#[inline(always)]
fn emit_quad_u8_interleaved2<W: U8WindowStore>(
    store: W,
    (c0, c1): ([usize; 4], [usize; 4]),
    (table, lens): (&[[u8; 16]; 256], &[u8; 256]),
    (w0, w1): (&mut [u8; 128], &mut [u8; 128]),
) -> (usize, usize) {
    store.copy_phrase(&table[c0[0]], &mut w0[0..W::WIDTH]);
    store.copy_phrase(&table[c1[0]], &mut w1[0..W::WIDTH]);
    let mut p0 = usize::from(lens[c0[0]] & PHRASE_LEN_BOUND_MASK);
    let mut p1 = usize::from(lens[c1[0]] & PHRASE_LEN_BOUND_MASK);
    macro_rules! step {
        ($i:literal) => {
            store.copy_phrase(&table[c0[$i]], &mut w0[p0..p0 + W::WIDTH]);
            store.copy_phrase(&table[c1[$i]], &mut w1[p1..p1 + W::WIDTH]);
            p0 += usize::from(lens[c0[$i]] & PHRASE_LEN_BOUND_MASK);
            p1 += usize::from(lens[c1[$i]] & PHRASE_LEN_BOUND_MASK);
        };
    }
    step!(1);
    step!(2);
    step!(3);
    (p0, p1)
}

/// Emit 4 packed `U12` phrases per half across two disjoint 128B windows, interleaving `k = 0..4`
/// across both halves (`2 * 4 = 8` live codes, 0 register spills on ARM64 and x86_64, and zero
/// per-token bounds checks since `3 * 31 + 16 = 109 <= 128`).
#[inline(always)]
fn emit_quad_u12_interleaved2<
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
    W: U12WindowStore,
>(
    store: W,
    (c0, c1): ([usize; 4], [usize; 4]),
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    (w0, w1): (&mut [u8; 128], &mut [u8; 128]),
) -> (usize, usize) {
    let m0 = meta[c0[0]];
    let m1 = meta[c1[0]];
    store.copy_phrase(dict_bytes, (m0 as usize) & OFF_MASK, &mut w0[0..W::WIDTH]);
    store.copy_phrase(dict_bytes, (m1 as usize) & OFF_MASK, &mut w1[0..W::WIDTH]);
    let mut p0 = (m0 >> U12_META_LEN_SHIFT) as usize;
    let mut p1 = (m1 >> U12_META_LEN_SHIFT) as usize;
    macro_rules! step {
        ($i:literal) => {
            let m0 = meta[c0[$i]];
            let m1 = meta[c1[$i]];
            store.copy_phrase(
                dict_bytes,
                (m0 as usize) & OFF_MASK,
                &mut w0[p0..p0 + W::WIDTH],
            );
            store.copy_phrase(
                dict_bytes,
                (m1 as usize) & OFF_MASK,
                &mut w1[p1..p1 + W::WIDTH],
            );
            p0 += (m0 >> U12_META_LEN_SHIFT) as usize;
            p1 += (m1 >> U12_META_LEN_SHIFT) as usize;
        };
    }
    step!(1);
    step!(2);
    step!(3);
    (p0, p1)
}

/// Run the 0-spill interleaved 2-half `U8` body loop (`HAS_LP = false`), slicing both input
/// halves to the same `byte_len = max_quads * 4` so LLVM CSEs stream lengths and uses shrinking
/// output slices guarded by `out0.len().min(out1.len()) < 128`.
/// Run the 4-way quarter-chunk `U8` body-only SIMD loop (`!has_long_prefixes`) with 4 independent
/// output-pointer chains to saturate modern OoO load/store pipes.
#[inline(always)]
fn decode_four_quarter_u8_body_quads<W: U8WindowStore>(
    store: W,
    (table, lens): (&[[u8; 16]; 256], &[u8; 256]),
    payload: &[u8],
    (starts, max_quads): ([usize; 4], usize),
    [mut out0, mut out1, mut out2, mut out3]: [&mut [u8]; 4],
) -> (usize, [usize; 4]) {
    if max_quads == 0 {
        return (0, [0; 4]);
    }
    let byte_len = max_quads * 4;
    let s0 = &payload[starts[0]..starts[0] + byte_len];
    let s1 = &payload[starts[1]..starts[1] + byte_len];
    let s2 = &payload[starts[2]..starts[2] + byte_len];
    let s3 = &payload[starts[3]..starts[3] + byte_len];
    let orig_lens = [out0.len(), out1.len(), out2.len(), out3.len()];
    let mut in_off = 0usize;

    while in_off + 4 <= byte_len {
        if out0.len().min(out1.len()).min(out2.len()).min(out3.len()) < 128 {
            break;
        }
        let (Some(c0), Some(c1), Some(w0), Some(w1)) = (
            s0.get(in_off..).and_then(|s| s.first_chunk::<4>()),
            s1.get(in_off..).and_then(|s| s.first_chunk::<4>()),
            out0.first_chunk_mut::<128>(),
            out1.first_chunk_mut::<128>(),
        ) else {
            break;
        };
        let (a0, a1) = emit_quad_u8_interleaved2(
            store,
            (unpack_u8_quad(*c0), unpack_u8_quad(*c1)),
            (table, lens),
            (w0, w1),
        );
        out0 = &mut out0[a0..];
        out1 = &mut out1[a1..];

        let (Some(c2), Some(c3), Some(w2), Some(w3)) = (
            s2.get(in_off..).and_then(|s| s.first_chunk::<4>()),
            s3.get(in_off..).and_then(|s| s.first_chunk::<4>()),
            out2.first_chunk_mut::<128>(),
            out3.first_chunk_mut::<128>(),
        ) else {
            break;
        };
        let (a2, a3) = emit_quad_u8_interleaved2(
            store,
            (unpack_u8_quad(*c2), unpack_u8_quad(*c3)),
            (table, lens),
            (w2, w3),
        );
        out2 = &mut out2[a2..];
        out3 = &mut out3[a3..];
        in_off += 4;
    }
    (
        in_off,
        [
            orig_lens[0] - out0.len(),
            orig_lens[1] - out1.len(),
            orig_lens[2] - out2.len(),
            orig_lens[3] - out3.len(),
        ],
    )
}

/// Run the 2-half `U8` body-only SIMD loop (`HAS_LP = false`), slicing both input halves to the
/// same `byte_len = max_quads * 4` so LLVM CSEs stream lengths and uses shrinking output slices
/// guarded by `out0.len().min(out1.len()) < 128`.
#[inline(always)]
fn decode_two_half_u8_body_quads<W: U8WindowStore>(
    store: W,
    (table, lens): (&[[u8; 16]; 256], &[u8; 256]),
    payload: &[u8],
    (starts, max_quads): ([usize; 2], usize),
    [mut out0, mut out1]: [&mut [u8]; 2],
) -> (usize, [usize; 2]) {
    if max_quads == 0 {
        return (0, [0; 2]);
    }
    let byte_len = max_quads * 4;
    let s0 = &payload[starts[0]..starts[0] + byte_len];
    let s1 = &payload[starts[1]..starts[1] + byte_len];
    let orig_lens = [out0.len(), out1.len()];
    let mut in_off = 0usize;

    while in_off + 4 <= byte_len {
        if out0.len().min(out1.len()) < 128 {
            break;
        }
        if let (Some(c0), Some(c1), Some(w0), Some(w1)) = (
            s0.get(in_off..).and_then(|s| s.first_chunk::<4>()),
            s1.get(in_off..).and_then(|s| s.first_chunk::<4>()),
            out0.first_chunk_mut::<128>(),
            out1.first_chunk_mut::<128>(),
        ) {
            let (a0, a1) = emit_quad_u8_interleaved2(
                store,
                (unpack_u8_quad(*c0), unpack_u8_quad(*c1)),
                (table, lens),
                (w0, w1),
            );
            out0 = &mut out0[a0..];
            out1 = &mut out1[a1..];
        }
        in_off += 4;
    }
    (
        in_off,
        [orig_lens[0] - out0.len(), orig_lens[1] - out1.len()],
    )
}

/// Run the 2-half `U8` `LongPrefix`-aware loop (`HAS_LP = true`): peels any leading LP token at
/// lane 0 of either half directly inline (without re-entering `simd.vectorize`), runs interleaved
/// 128B fast quads when all remaining body lanes are clean, and otherwise advances each LP half
/// just past its LP token so the next iteration aligns immediately on the new row's body tokens.
#[inline(always)]
fn decode_two_half_u8_lp_quads<S: Simd>(
    simd: S,
    tables: LpTablesU8<'_>,
    payload: &[u8],
    [tokens0, tokens1]: [Range<usize>; 2],
    [mut out0, mut out1]: [&mut [u8]; 2],
) -> ([usize; 2], [usize; 2]) {
    let body_count = usize::from(tables.sym.body_count);
    let store = U8Store128(simd);
    let orig_lens = [out0.len(), out1.len()];
    let mut tok0 = tokens0.start;
    let mut tok1 = tokens1.start;
    let end0 = tokens0.end;
    let end1 = tokens1.end;

    while tok0 + 4 <= end0 && tok1 + 4 <= end1 && out0.len().min(out1.len()) >= 128 {
        let (Some(ch0), Some(ch1)) = (
            payload.get(tok0..).and_then(|s| s.first_chunk::<4>()),
            payload.get(tok1..).and_then(|s| s.first_chunk::<4>()),
        ) else {
            break;
        };
        let c0 = unpack_u8_quad(*ch0);
        let c1 = unpack_u8_quad(*ch1);
        let clean0 = c0[0].max(c0[1]).max(c0[2].max(c0[3])) < body_count;
        let clean1 = c1[0].max(c1[1]).max(c1[2].max(c1[3])) < body_count;
        if clean0
            && clean1
            && let (Some(w0), Some(w1)) =
                (out0.first_chunk_mut::<128>(), out1.first_chunk_mut::<128>())
        {
            let (a0, a1) =
                emit_quad_u8_interleaved2(store, (c0, c1), (tables.table, tables.lens), (w0, w1));
            out0 = &mut out0[a0..];
            out1 = &mut out1[a1..];
            tok0 += 4;
            tok1 += 4;
        } else {
            tok0 += emit_lp_half_u8(simd, tables, c0, clean0, &mut out0);
            tok1 += emit_lp_half_u8(simd, tables, c1, clean1, &mut out1);
        }
    }
    (
        [tok0, tok1],
        [orig_lens[0] - out0.len(), orig_lens[1] - out1.len()],
    )
}

#[inline(always)]
fn emit_lp_half_u8<S: Simd>(
    simd: S,
    tables: LpTablesU8<'_>,
    codes: [usize; 4],
    clean: bool,
    out: &mut &mut [u8],
) -> usize {
    let (consumed, adv) = if clean && let Some(w) = out.first_chunk_mut::<128>() {
        (
            4,
            emit_quad_u8(U8Store128(simd), codes, tables.table, tables.lens, w),
        )
    } else {
        emit_lp_until_after_lp_u8(simd, tables, codes, out)
    };
    let slice = std::mem::take(out);
    *out = &mut slice[adv..];
    consumed
}

/// Emit body tokens in `codes` up through the first `LongPrefix` token inline (no `simd.vectorize`
/// re-entry), returning `(tokens_consumed, bytes_written)` so the caller's next quad starts right
/// after the `LongPrefix` on the new row's body tokens.
#[inline(always)]
fn emit_lp_until_after_lp_u8<S: Simd>(
    simd: S,
    tables: LpTablesU8<'_>,
    codes: [usize; 4],
    out: &mut [u8],
) -> (usize, usize) {
    let body_count = usize::from(tables.sym.body_count);
    let mut written = 0usize;
    for (k, code) in codes.into_iter().enumerate() {
        emit_lp_or_body_u8(simd, tables, code, out, &mut written);
        if code >= body_count {
            return (k + 1, written);
        }
    }
    (4, written)
}

/// Peel 0 or 1 leading odd-indexed body-only `U12` token from one stream so the 2-half body quad
/// loop always starts on an even token boundary (`bit_shift == 0`).
#[inline(always)]
fn peel_odd_u12_start<S: Simd, const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>(
    simd: S,
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    payload: &[u8],
    tokens: &mut Range<usize>,
    out: &mut &mut [u8],
) {
    if tokens.start >= tokens.end || (tokens.start & 1) == 0 {
        return;
    }
    let code = read_u12_token(payload, tokens.start) & (N - 1);
    let m = meta[code];
    let off = (m as usize) & OFF_MASK;
    let len = (m >> U12_META_LEN_SHIFT) as usize;
    if let Some(dst) = out.first_chunk_mut::<16>() {
        u8x16::from_slice(simd, &dict_bytes[off..off + 16]).store_slice(dst);
    } else {
        out[..len].copy_from_slice(&dict_bytes[off..off + len]);
    }
    tokens.start += 1;
    let slice = std::mem::take(out);
    *out = &mut slice[len..];
}

/// Run the 0-spill interleaved 2-half `U12` body loop (`HAS_LP = false`) over even-aligned
/// streams (`bit_shift == 0`), slicing both input halves to the same `stream_len = max_quads * 6 + 2`
/// and advancing shrinking output slices guarded by `out0.len().min(out1.len()) < 128`.
#[inline(always)]
fn decode_two_half_bitpacked_body_quads<
    const W: usize,
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
    S: U12WindowStore,
>(
    store: S,
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    payload: &[u8],
    (starts, max_quads): ([usize; 2], usize),
    [mut out0, mut out1]: [&mut [u8]; 2],
) -> (usize, [usize; 2]) {
    let orig_lens = [out0.len(), out1.len()];
    let mut done = 0usize;
    let total = max_quads * 4;
    while done < total {
        if out0.len().min(out1.len()) < 128 {
            break;
        }
        let (Some(w0), Some(w1)) = (out0.first_chunk_mut::<128>(), out1.first_chunk_mut::<128>())
        else {
            break;
        };
        let (a0, a1) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, S>(
            store,
            (
                unpack_bitpacked_quad::<W, N>(payload, starts[0] + done),
                unpack_bitpacked_quad::<W, N>(payload, starts[1] + done),
            ),
            (meta, dict_bytes),
            (w0, w1),
        );
        out0 = &mut out0[a0..];
        out1 = &mut out1[a1..];
        done += 4;
    }
    (done, [orig_lens[0] - out0.len(), orig_lens[1] - out1.len()])
}

#[inline(always)]
fn decode_four_quarter_bitpacked_body_quads<
    const W: usize,
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
    S: U12WindowStore,
>(
    store: S,
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    payload: &[u8],
    (starts, max_quads): ([usize; 4], usize),
    [mut out0, mut out1, mut out2, mut out3]: [&mut [u8]; 4],
) -> (usize, [usize; 4]) {
    let orig_lens = [out0.len(), out1.len(), out2.len(), out3.len()];
    let mut done = 0usize;
    let total = max_quads * 4;
    while done < total {
        if out0.len().min(out1.len()).min(out2.len()).min(out3.len()) < 128 {
            break;
        }
        let (Some(w0), Some(w1)) = (out0.first_chunk_mut::<128>(), out1.first_chunk_mut::<128>())
        else {
            break;
        };
        let (a0, a1) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, S>(
            store,
            (
                unpack_bitpacked_quad::<W, N>(payload, starts[0] + done),
                unpack_bitpacked_quad::<W, N>(payload, starts[1] + done),
            ),
            (meta, dict_bytes),
            (w0, w1),
        );
        out0 = &mut out0[a0..];
        out1 = &mut out1[a1..];

        let (Some(w2), Some(w3)) = (out2.first_chunk_mut::<128>(), out3.first_chunk_mut::<128>())
        else {
            break;
        };
        let (a2, a3) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, S>(
            store,
            (
                unpack_bitpacked_quad::<W, N>(payload, starts[2] + done),
                unpack_bitpacked_quad::<W, N>(payload, starts[3] + done),
            ),
            (meta, dict_bytes),
            (w2, w3),
        );
        out2 = &mut out2[a2..];
        out3 = &mut out3[a3..];
        done += 4;
    }
    (
        done,
        [
            orig_lens[0] - out0.len(),
            orig_lens[1] - out1.len(),
            orig_lens[2] - out2.len(),
            orig_lens[3] - out3.len(),
        ],
    )
}

/// Run the 4-way quarter-chunk `U12` body-only SIMD loop (`!has_long_prefixes`) with 4 independent
/// output-pointer chains to saturate modern OoO load/store pipes.
#[inline(always)]
fn decode_four_quarter_u12_body_quads<
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
    W: U12WindowStore,
>(
    store: W,
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    payload: &[u8],
    (byte_starts, max_quads): ([usize; 4], usize),
    [mut out0, mut out1, mut out2, mut out3]: [&mut [u8]; 4],
) -> (usize, [usize; 4]) {
    if max_quads == 0 {
        return (0, [0; 4]);
    }
    let stream_len = max_quads * 6 + 2;
    let s0 = &payload[byte_starts[0]..byte_starts[0] + stream_len];
    let s1 = &payload[byte_starts[1]..byte_starts[1] + stream_len];
    let s2 = &payload[byte_starts[2]..byte_starts[2] + stream_len];
    let s3 = &payload[byte_starts[3]..byte_starts[3] + stream_len];
    let orig_lens = [out0.len(), out1.len(), out2.len(), out3.len()];
    let mut in_off = 0usize;

    while in_off + 8 <= stream_len {
        if out0.len().min(out1.len()).min(out2.len()).min(out3.len()) < 128 {
            break;
        }
        let (Some(c0), Some(c1), Some(w0), Some(w1)) = (
            s0.get(in_off..).and_then(|s| s.first_chunk::<8>()),
            s1.get(in_off..).and_then(|s| s.first_chunk::<8>()),
            out0.first_chunk_mut::<128>(),
            out1.first_chunk_mut::<128>(),
        ) else {
            break;
        };
        let (a0, a1) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, W>(
            store,
            (unpack_u12_quad::<N>(*c0, 0), unpack_u12_quad::<N>(*c1, 0)),
            (meta, dict_bytes),
            (w0, w1),
        );
        out0 = &mut out0[a0..];
        out1 = &mut out1[a1..];

        let (Some(c2), Some(c3), Some(w2), Some(w3)) = (
            s2.get(in_off..).and_then(|s| s.first_chunk::<8>()),
            s3.get(in_off..).and_then(|s| s.first_chunk::<8>()),
            out2.first_chunk_mut::<128>(),
            out3.first_chunk_mut::<128>(),
        ) else {
            break;
        };
        let (a2, a3) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, W>(
            store,
            (unpack_u12_quad::<N>(*c2, 0), unpack_u12_quad::<N>(*c3, 0)),
            (meta, dict_bytes),
            (w2, w3),
        );
        out2 = &mut out2[a2..];
        out3 = &mut out3[a3..];
        in_off += 6;
    }
    (
        (in_off / 6) * 4,
        [
            orig_lens[0] - out0.len(),
            orig_lens[1] - out1.len(),
            orig_lens[2] - out2.len(),
            orig_lens[3] - out3.len(),
        ],
    )
}

/// Run the 2-half `U12` body-only SIMD loop (`HAS_LP = false`), slicing both input halves to the
/// same `stream_len = max_quads * 6 + 2` and advancing shrinking output slices guarded by
/// `out0.len().min(out1.len()) < 128`.
#[inline(always)]
fn decode_two_half_u12_body_quads<
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
    W: U12WindowStore,
>(
    store: W,
    (meta, dict_bytes): (&[u32; N], &[u8; BYTES_LEN]),
    payload: &[u8],
    (byte_starts, max_quads): ([usize; 2], usize),
    [mut out0, mut out1]: [&mut [u8]; 2],
) -> (usize, [usize; 2]) {
    if max_quads == 0 {
        return (0, [0; 2]);
    }
    let stream_len = max_quads * 6 + 2;
    let s0 = &payload[byte_starts[0]..byte_starts[0] + stream_len];
    let s1 = &payload[byte_starts[1]..byte_starts[1] + stream_len];
    let orig_lens = [out0.len(), out1.len()];
    let mut in_off = 0usize;

    while in_off + 8 <= stream_len {
        if out0.len().min(out1.len()) < 128 {
            break;
        }
        if let (Some(c0), Some(c1), Some(w0), Some(w1)) = (
            s0.get(in_off..).and_then(|s| s.first_chunk::<8>()),
            s1.get(in_off..).and_then(|s| s.first_chunk::<8>()),
            out0.first_chunk_mut::<128>(),
            out1.first_chunk_mut::<128>(),
        ) {
            let (a0, a1) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, W>(
                store,
                (unpack_u12_quad::<N>(*c0, 0), unpack_u12_quad::<N>(*c1, 0)),
                (meta, dict_bytes),
                (w0, w1),
            );
            out0 = &mut out0[a0..];
            out1 = &mut out1[a1..];
        }
        in_off += 6;
    }
    (
        (in_off / 6) * 4,
        [orig_lens[0] - out0.len(), orig_lens[1] - out1.len()],
    )
}

/// Run the 2-half `U12` `LongPrefix`-aware loop (`HAS_LP = true`): peels any leading LP token at
/// lane 0 of either half directly inline (without re-entering `simd.vectorize`), runs interleaved
/// 128B fast quads when all remaining body lanes are clean, and otherwise advances each LP half
/// just past its LP token so the next iteration aligns immediately on the new row's body tokens.
#[inline(always)]
fn decode_two_half_u12_lp_quads<
    S: Simd,
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
>(
    simd: S,
    tables: LpTablesU12<'_, N, BYTES_LEN>,
    payload: &[u8],
    [tokens0, tokens1]: [Range<usize>; 2],
    [mut out0, mut out1]: [&mut [u8]; 2],
) -> ([usize; 2], [usize; 2]) {
    let body_count = usize::from(tables.sym.body_count);
    let store = U12Store128(simd);
    let orig_lens = [out0.len(), out1.len()];
    let mut tok0 = tokens0.start;
    let mut tok1 = tokens1.start;
    let end0 = tokens0.end;
    let end1 = tokens1.end;

    while tok0 + 4 <= end0 && tok1 + 4 <= end1 && out0.len().min(out1.len()) >= 128 {
        let bo0 = u12_byte_offset(tok0);
        let bo1 = u12_byte_offset(tok1);
        let (Some(ch0), Some(ch1)) = (
            payload.get(bo0..).and_then(|s| s.first_chunk::<8>()),
            payload.get(bo1..).and_then(|s| s.first_chunk::<8>()),
        ) else {
            break;
        };
        let c0 = unpack_u12_quad::<N>(*ch0, (tok0 & 1) * 4);
        let c1 = unpack_u12_quad::<N>(*ch1, (tok1 & 1) * 4);
        let clean0 = c0[0].max(c0[1]).max(c0[2].max(c0[3])) < body_count;
        let clean1 = c1[0].max(c1[1]).max(c1[2].max(c1[3])) < body_count;
        if clean0
            && clean1
            && let (Some(w0), Some(w1)) =
                (out0.first_chunk_mut::<128>(), out1.first_chunk_mut::<128>())
        {
            let (a0, a1) = emit_quad_u12_interleaved2::<N, BYTES_LEN, OFF_MASK, _>(
                store,
                (c0, c1),
                (tables.meta, tables.dict_bytes),
                (w0, w1),
            );
            out0 = &mut out0[a0..];
            out1 = &mut out1[a1..];
            tok0 += 4;
            tok1 += 4;
        } else {
            tok0 +=
                emit_lp_half_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, c0, clean0, &mut out0);
            tok1 +=
                emit_lp_half_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, c1, clean1, &mut out1);
        }
    }
    (
        [tok0, tok1],
        [orig_lens[0] - out0.len(), orig_lens[1] - out1.len()],
    )
}

#[inline(always)]
fn emit_lp_half_u12<S: Simd, const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>(
    simd: S,
    tables: LpTablesU12<'_, N, BYTES_LEN>,
    codes: [usize; 4],
    clean: bool,
    out: &mut &mut [u8],
) -> usize {
    let (consumed, adv) = if clean && let Some(w) = out.first_chunk_mut::<128>() {
        (
            4,
            emit_quad_u12::<N, BYTES_LEN, OFF_MASK, _>(
                U12Store128(simd),
                codes,
                tables.meta,
                tables.dict_bytes,
                w,
            ),
        )
    } else {
        emit_lp_until_after_lp_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, codes, out)
    };
    let slice = std::mem::take(out);
    *out = &mut slice[adv..];
    consumed
}

/// Emit body tokens in `codes` up through the first `LongPrefix` token inline (no `simd.vectorize`
/// re-entry), returning `(tokens_consumed, bytes_written)` so the caller's next quad starts right
/// after the `LongPrefix` on the new row's body tokens.
#[inline(always)]
fn emit_lp_until_after_lp_u12<
    S: Simd,
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
>(
    simd: S,
    tables: LpTablesU12<'_, N, BYTES_LEN>,
    codes: [usize; 4],
    out: &mut [u8],
) -> (usize, usize) {
    let body_count = usize::from(tables.sym.body_count);
    let mut written = 0usize;
    for (k, code) in codes.into_iter().enumerate() {
        emit_lp_or_body_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, code, out, &mut written);
        if code >= body_count {
            return (k + 1, written);
        }
    }
    (4, written)
}

/// Borrowed `SymbolTable` + `U8` decode arrays for `LongPrefix`-aware SIMD loops.
#[derive(Clone, Copy)]
struct LpTablesU8<'a> {
    sym: &'a SymbolTable,
    table: &'a [[u8; 16]; 256],
    lens: &'a [u8; 256],
}

/// Borrowed `SymbolTable` + packed `U12` decode arrays for `LongPrefix`-aware SIMD loops.
#[derive(Clone, Copy)]
struct LpTablesU12<'a, const N: usize, const BYTES_LEN: usize> {
    sym: &'a SymbolTable,
    meta: &'a [u32; N],
    dict_bytes: &'a [u8; BYTES_LEN],
}

/// Emit one `U8` token that may be either a `table16` body phrase (`code < body_count`) or a
/// self-delimiting token-0 `LongPrefix` (`code >= body_count`).
#[inline(always)]
fn emit_lp_or_body_u8<S: Simd>(
    simd: S,
    tables: LpTablesU8<'_>,
    code: usize,
    out: &mut [u8],
    pos: &mut usize,
) {
    let body_count = usize::from(tables.sym.body_count);
    let p = *pos;
    if code < body_count {
        if let Some(dst) = out
            .get_mut(p..)
            .and_then(|slice| slice.first_chunk_mut::<16>())
        {
            u8x16::from_slice(simd, &tables.table[code]).store_slice(dst);
            *pos = p + usize::from(tables.lens[code]);
        } else {
            let len = usize::from(tables.lens[code]);
            out[p..p + len].copy_from_slice(&tables.table[code][..len]);
            *pos = p + len;
        }
    } else {
        let prefix = tables.sym.long_prefix(code - body_count);
        copy_simd_inline(simd, prefix, &mut out[p..p + prefix.len()]);
        *pos = p + prefix.len();
    }
}

/// Emit one packed `U12` token that may be either a body phrase (`code < body_count`) or a
/// self-delimiting token-0 `LongPrefix` (`code >= body_count`).
#[inline(always)]
fn emit_lp_or_body_u12<S: Simd, const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>(
    simd: S,
    tables: LpTablesU12<'_, N, BYTES_LEN>,
    code: usize,
    out: &mut [u8],
    pos: &mut usize,
) {
    let body_count = usize::from(tables.sym.body_count);
    let p = *pos;
    if code < body_count {
        let m = tables.meta[code];
        let off = (m as usize) & OFF_MASK;
        let len = (m >> U12_META_LEN_SHIFT) as usize;
        if let Some(dst) = out
            .get_mut(p..)
            .and_then(|slice| slice.first_chunk_mut::<16>())
        {
            u8x16::from_slice(simd, &tables.dict_bytes[off..off + 16]).store_slice(dst);
        } else {
            out[p..p + len].copy_from_slice(&tables.dict_bytes[off..off + len]);
        }
        *pos = p + len;
    } else {
        let prefix = tables.sym.long_prefix(code - body_count);
        copy_simd_inline(simd, prefix, &mut out[p..p + prefix.len()]);
        *pos = p + prefix.len();
    }
}

/// Single-stream `LongPrefix`-aware `U8` SIMD decoder used by
/// [`SymbolTable::decode_tokens_long_prefix_simd`] and the 2-half `LongPrefix` tail.
/// Peels leading `LongPrefix` tokens inline and runs 128B fast quads on all-body quads.
#[inline(always)]
fn decode_lp_tail_stream_u8<S: Simd>(
    simd: S,
    tables: LpTablesU8<'_>,
    payload: &[u8],
    tokens: Range<usize>,
    mut target: &mut [u8],
) {
    if tokens.is_empty() {
        return;
    }
    let body_count = usize::from(tables.sym.body_count);
    let store = U8Store128(simd);
    let mut tok = tokens.start;
    let end = tokens.end;
    while tok + 4 <= end {
        let Some(chunk) = payload.get(tok..).and_then(|s| s.first_chunk::<4>()) else {
            break;
        };
        let qc = unpack_u8_quad(*chunk);
        if qc[0].max(qc[1]).max(qc[2].max(qc[3])) < body_count
            && let Some(window) = target.first_chunk_mut::<128>()
        {
            let adv = emit_quad_u8(store, qc, tables.table, tables.lens, window);
            target = &mut target[adv..];
            tok += 4;
        } else {
            let (consumed, written) = emit_lp_until_after_lp_u8(simd, tables, qc, target);
            target = &mut target[written..];
            tok += consumed;
        }
    }
    let mut written = 0usize;
    for &byte in &payload[tok..end] {
        emit_lp_or_body_u8(simd, tables, usize::from(byte), target, &mut written);
    }
}

/// Single-stream `LongPrefix`-aware packed `U12` SIMD decoder used by
/// [`SymbolTable::decode_tokens_long_prefix_simd`] and the 2-half `LongPrefix` tail.
/// Peels leading `LongPrefix` tokens inline and runs 128B fast quads on all-body quads.
#[inline(always)]
fn decode_lp_tail_stream_u12<
    S: Simd,
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
>(
    simd: S,
    tables: LpTablesU12<'_, N, BYTES_LEN>,
    payload: &[u8],
    tokens: Range<usize>,
    mut target: &mut [u8],
) {
    let body_count = usize::from(tables.sym.body_count);
    let store = U12Store128(simd);
    let mut tok = tokens.start;
    let end = tokens.end;
    while tok + 4 <= end {
        let bo = u12_byte_offset(tok);
        let Some(chunk) = payload.get(bo..).and_then(|s| s.first_chunk::<8>()) else {
            break;
        };
        let qc = unpack_u12_quad::<N>(*chunk, (tok & 1) * 4);
        if qc[0].max(qc[1]).max(qc[2].max(qc[3])) < body_count
            && let Some(window) = target.first_chunk_mut::<128>()
        {
            let adv = emit_quad_u12::<N, BYTES_LEN, OFF_MASK, _>(
                store,
                qc,
                tables.meta,
                tables.dict_bytes,
                window,
            );
            target = &mut target[adv..];
            tok += 4;
        } else {
            let (consumed, written) =
                emit_lp_until_after_lp_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, qc, target);
            target = &mut target[written..];
            tok += consumed;
        }
    }
    // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
    let mask = N - 1;
    let mut written = 0usize;
    for tok_idx in tok..end {
        let code = read_u12_token(payload, tok_idx) & mask;
        emit_lp_or_body_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, code, target, &mut written);
    }
}

/// Branchless single `W`-bit (`W in {9, 10, 11}`) token read at `token_index`.
#[inline(always)]
pub(crate) fn read_bitpacked_token<const W: usize>(payload: &[u8], token_index: usize) -> usize {
    let bit_pos = token_index * W;
    let byte_off = bit_pos >> 3;
    let bit_rem = bit_pos & 7;
    let mask = (1usize << W) - 1;
    if let Some(chunk) = payload.get(byte_off..).and_then(|s| s.first_chunk::<4>()) {
        ((u32::from_le_bytes(*chunk) as usize) >> bit_rem) & mask
    } else {
        let b0 = usize::from(payload[byte_off]);
        let b1 = usize::from(payload.get(byte_off + 1).copied().unwrap_or(0));
        let b2 = usize::from(payload.get(byte_off + 2).copied().unwrap_or(0));
        ((b0 | (b1 << 8) | (b2 << 16)) >> bit_rem) & mask
    }
}

/// Read a single token code at `token_index` for any [`SymbolWidth`].
#[inline(always)]
pub(crate) fn read_packed_token(width: SymbolWidth, payload: &[u8], token_index: usize) -> usize {
    match width {
        SymbolWidth::U8 => usize::from(payload[token_index]),
        SymbolWidth::U9 => read_bitpacked_token::<9>(payload, token_index),
        SymbolWidth::U10 => read_bitpacked_token::<10>(payload, token_index),
        SymbolWidth::U11 => read_bitpacked_token::<11>(payload, token_index),
        SymbolWidth::U12 => read_u12_token(payload, token_index),
    }
}

#[inline(always)]
fn unpack_bitpacked_quad<const W: usize, const N: usize>(payload: &[u8], ti: usize) -> [usize; 4] {
    let bit_pos = ti * W;
    let byte_off = bit_pos >> 3;
    let bit_rem = bit_pos & 7;
    let word = u64::from_le_bytes(
        *payload[byte_off..]
            .first_chunk::<8>()
            .expect("bitpacked quad fits inside payload"),
    ) >> bit_rem;
    let mask = ((1u64 << W) - 1) & ((N - 1) as u64);
    [
        crate::util::u64_to_usize(word & mask),
        crate::util::u64_to_usize((word >> W) & mask),
        crate::util::u64_to_usize((word >> (2 * W)) & mask),
        crate::util::u64_to_usize((word >> (3 * W)) & mask),
    ]
}

#[inline(always)]
fn bitpacked_avail_quads<const W: usize>(payload_len: usize, start: usize, end: usize) -> usize {
    if payload_len < 8 || end <= start {
        return 0;
    }
    let safe_end_tok = (((payload_len - 8) * 8 + 7) / W + 1).min(end);
    safe_end_tok.saturating_sub(start) / 4
}

fn decode_lp_tail_stream_packed<
    S: Simd,
    const N: usize,
    const BYTES_LEN: usize,
    const OFF_MASK: usize,
>(
    simd: S,
    tables: LpTablesU12<'_, N, BYTES_LEN>,
    payload: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
) {
    let mask = N - 1;
    let width = tables.sym.width;
    let mut written = 0usize;
    for tok_idx in tokens {
        let code = read_packed_token(width, payload, tok_idx) & mask;
        emit_lp_or_body_u12::<S, N, BYTES_LEN, OFF_MASK>(simd, tables, code, target, &mut written);
    }
}

#[inline]
fn decode_ra_inline_bitpacked<const W: usize, const ALL_INLINE: bool>(
    table: &SymbolTable,
    entries: &[InlineSymEntry],
    payload: &[u8],
    tokens: Range<usize>,
    dst: &mut [u8],
) -> usize {
    let mask = entries.len() - 1;
    let mut pos = 0usize;
    let mut ti = tokens.start;
    let end = tokens.end;
    while ti < end && pos + 16 <= dst.len() {
        let code = read_bitpacked_token::<W>(payload, ti) & mask;
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            e.write_16(&mut dst[pos..pos + 16]);
            pos += e.inline_len();
        } else {
            let p = table.phrase(code);
            dst[pos..pos + p.len()].copy_from_slice(p);
            pos += p.len();
        }
        ti += 1;
    }
    while ti < end && pos < dst.len() {
        let code = read_bitpacked_token::<W>(payload, ti) & mask;
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            let take = e.inline_len().min(dst.len() - pos);
            e.write_exact(&mut dst[pos..], take);
            pos += take;
        } else {
            let p = table.phrase(code);
            let take = p.len().min(dst.len() - pos);
            dst[pos..pos + take].copy_from_slice(&p[..take]);
            pos += take;
        }
        ti += 1;
    }
    pos
}

/// Branchless single 12-bit token read at arbitrary (even or odd) token index `token_index`.
#[inline(always)]
pub(crate) fn read_u12_token(payload: &[u8], token_index: usize) -> usize {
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

/// Compact 16-byte L1-resident random-access decode entry (`128`-bit load gives both phrase bytes
/// and length in one cache access, avoiding `u12_meta -> u12_bytes` pointer chasing).
///
/// - Inline (`(hi as i64) < 0`, `len in 1..=14`): `lo` holds bytes `0..8`, `hi & 0x0000_FFFF_FFFF_FFFF`
///   holds bytes `8..14`, `(hi >> 48) & 0x0F` holds `len`, bit 63 is set.
/// - Out-of-line (`(hi as i64) >= 0`, `len in 15..=16` or unused slot): falls back to
///   `SymbolTable::phrase(code)`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct InlineSymEntry {
    lo: u64,
    hi: u64,
}

impl InlineSymEntry {
    const OUT_OF_LINE: Self = Self { lo: 0, hi: 0 };

    #[inline(always)]
    fn from_inline(phrase: &[u8]) -> Self {
        let len = phrase.len();
        assert!(
            (1..=14).contains(&len),
            "InlineSymEntry::from_inline requires 1..=14 byte phrase"
        );
        let mut buf = [0u8; 16];
        buf[..len].copy_from_slice(phrase);
        let lo = u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        let hi_raw = u64::from_le_bytes([buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], 0, 0]);
        let hi = hi_raw | ((len as u64) << 48) | (1u64 << 63);
        Self { lo, hi }
    }

    #[inline(always)]
    const fn is_inline(self) -> bool {
        self.hi.cast_signed() < 0
    }

    #[inline(always)]
    const fn inline_len(self) -> usize {
        ((self.hi >> 48) & 0x0F) as usize
    }

    #[inline(always)]
    fn write_16(self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.lo.to_le_bytes());
        dst[8..16].copy_from_slice(&self.hi.to_le_bytes());
    }

    #[inline(always)]
    fn write_exact(self, dst: &mut [u8], take: usize) {
        let mut tmp = [0u8; 16];
        tmp[0..8].copy_from_slice(&self.lo.to_le_bytes());
        tmp[8..16].copy_from_slice(&self.hi.to_le_bytes());
        dst[..take].copy_from_slice(&tmp[..take]);
    }
}

impl SymbolTable {
    /// Build a power-of-two padded L1-compact [`InlineSymEntry`] decode table for fast single-row
    /// random access and `indices` / `indices_views` gathers.
    ///
    /// Returns `(entries, all_inline)`, where `all_inline` is `true` iff every active body phrase
    /// has length `<= 14`.
    pub(crate) fn build_inline_entries(&self) -> (Vec<InlineSymEntry>, bool) {
        if self.body_count == 0 {
            return (Vec::new(), true);
        }
        let cap = self.table_capacity();
        let mut entries = vec![InlineSymEntry::OUT_OF_LINE; cap];
        let mut all_inline = true;
        for (c, slot) in entries
            .iter_mut()
            .enumerate()
            .take(usize::from(self.body_count))
        {
            let p = self.phrase(c);
            if p.len() <= 14 {
                *slot = InlineSymEntry::from_inline(p);
            } else {
                all_inline = false;
            }
        }
        (entries, all_inline)
    }

    /// Fast single-row random-access decode using a prebuilt [`InlineSymEntry`] table.
    ///
    /// When `target` carries `>= 16 B` of trailing headroom past the row's decoded length, the
    /// hot path runs with zero per-token bounds checks and a single 128-bit load per token.
    #[inline]
    pub(crate) fn decode_ra_inline(
        &self,
        entries: &[InlineSymEntry],
        all_inline: bool,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || self.body_count == 0 || entries.is_empty() {
            return 0;
        }
        let (written_prefix, rest_tokens) =
            self.decode_prefix_long_token0(ScalarEmitter, payload, tokens, target);
        if rest_tokens.is_empty() {
            return written_prefix;
        }
        let body_dst = &mut target[written_prefix..];
        let body_written = match (self.width, all_inline) {
            (SymbolWidth::U8, true) => {
                decode_ra_inline_u8::<true>(self, entries, &payload[rest_tokens], body_dst)
            }
            (SymbolWidth::U8, false) => {
                decode_ra_inline_u8::<false>(self, entries, &payload[rest_tokens], body_dst)
            }
            (SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11, true) => {
                dispatch_bitpacked_width!(self.width, W => {
                    decode_ra_inline_bitpacked::<W, true>(
                        self, entries, payload, rest_tokens, body_dst,
                    )
                })
            }
            (SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11, false) => {
                dispatch_bitpacked_width!(self.width, W => {
                    decode_ra_inline_bitpacked::<W, false>(
                        self, entries, payload, rest_tokens, body_dst,
                    )
                })
            }
            (SymbolWidth::U12, true) => {
                decode_ra_inline_u12::<true>(self, entries, payload, rest_tokens, body_dst)
            }
            (SymbolWidth::U12, false) => {
                decode_ra_inline_u12::<false>(self, entries, payload, rest_tokens, body_dst)
            }
        };
        written_prefix + body_written
    }

    /// Decode the first `target.len()` bytes of `tokens` using a prebuilt [`InlineSymEntry`]
    /// table (used by `Delta16` backward-skip random access on pinned pages).
    #[inline]
    pub(crate) fn decode_prefix_inline(
        &self,
        entries: &[InlineSymEntry],
        all_inline: bool,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) -> usize {
        if tokens.is_empty() || target.is_empty() || self.body_count == 0 || entries.is_empty() {
            return 0;
        }
        let (written_prefix, rest_tokens) =
            self.decode_prefix_long_token0(ScalarEmitter, payload, tokens, target);
        let dst = &mut target[written_prefix..];
        if dst.is_empty() || rest_tokens.is_empty() {
            return written_prefix;
        }
        let mask = entries.len() - 1;
        let mut pos = 0usize;
        let mut ti = rest_tokens.start;
        let end = rest_tokens.end;
        while ti < end && pos + 16 <= dst.len() {
            let code = read_packed_token(self.width, payload, ti) & mask;
            let e = entries[code];
            if all_inline || e.is_inline() {
                e.write_16(&mut dst[pos..pos + 16]);
                pos += e.inline_len();
            } else {
                let p = self.phrase(code);
                dst[pos..pos + p.len()].copy_from_slice(p);
                pos += p.len();
            }
            ti += 1;
        }
        while ti < end && pos < dst.len() {
            let code = read_packed_token(self.width, payload, ti) & mask;
            let e = entries[code];
            if all_inline || e.is_inline() {
                let take = e.inline_len().min(dst.len() - pos);
                e.write_exact(&mut dst[pos..], take);
                pos += take;
            } else {
                let p = self.phrase(code);
                let take = p.len().min(dst.len() - pos);
                dst[pos..pos + take].copy_from_slice(&p[..take]);
                pos += take;
            }
            ti += 1;
        }
        written_prefix + pos
    }
}

#[inline]
fn decode_ra_inline_u8<const ALL_INLINE: bool>(
    table: &SymbolTable,
    entries: &[InlineSymEntry],
    compressed: &[u8],
    target: &mut [u8],
) -> usize {
    let mut ti = 0usize;
    let mut pos = 0usize;
    if ALL_INLINE {
        // 4-token unrolled 64-byte window: `inline_len <= 15` -> `3 * 15 + 16 = 61 <= 64`,
        // so all four 16-byte writes compile without bounds checks.
        while let Some(&[b0, b1, b2, b3]) = compressed.get(ti..).and_then(|s| s.first_chunk::<4>())
            && let Some(win) = target
                .get_mut(pos..)
                .and_then(|s| s.first_chunk_mut::<64>())
        {
            let e0 = entries[usize::from(b0)];
            let e1 = entries[usize::from(b1)];
            let e2 = entries[usize::from(b2)];
            let e3 = entries[usize::from(b3)];
            e0.write_16(&mut win[0..16]);
            let p1 = e0.inline_len();
            e1.write_16(&mut win[p1..p1 + 16]);
            let p2 = p1 + e1.inline_len();
            e2.write_16(&mut win[p2..p2 + 16]);
            let p3 = p2 + e2.inline_len();
            e3.write_16(&mut win[p3..p3 + 16]);
            pos += p3 + e3.inline_len();
            ti += 4;
        }
    }
    while ti < compressed.len() && pos + 16 <= target.len() {
        let code = usize::from(compressed[ti]);
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            e.write_16(&mut target[pos..pos + 16]);
            pos += e.inline_len();
        } else {
            let p = table.phrase(code);
            target[pos..pos + p.len()].copy_from_slice(p);
            pos += p.len();
        }
        ti += 1;
    }
    for &b in &compressed[ti..] {
        let code = usize::from(b);
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            let len = e.inline_len();
            let take = len.min(target.len() - pos);
            e.write_exact(&mut target[pos..], take);
            pos += take;
        } else {
            let p = table.phrase(code);
            let take = p.len().min(target.len() - pos);
            target[pos..pos + take].copy_from_slice(&p[..take]);
            pos += take;
        }
    }
    pos
}

#[inline]
fn decode_ra_inline_u12<const ALL_INLINE: bool>(
    table: &SymbolTable,
    entries: &[InlineSymEntry],
    payload: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
) -> usize {
    let mask = entries.len() - 1;
    let mut ti = tokens.start;
    let end = tokens.end;
    let mut pos = 0usize;
    if ALL_INLINE && ti < end && (ti & 1) != 0 && pos + 16 <= target.len() {
        let code = read_u12_token(payload, ti) & mask;
        let e = entries[code];
        e.write_16(&mut target[pos..pos + 16]);
        pos += e.inline_len();
        ti += 1;
    }
    if ALL_INLINE {
        let mut byte_off = u12_byte_offset(ti);
        // 2-token aligned pair loop: `inline_len <= 15` -> `15 + 16 = 31 <= 32`, zero bounds checks.
        while ti + 2 <= end
            && let Some(&triple) = payload.get(byte_off..).and_then(|s| s.first_chunk::<3>())
            && let Some(win) = target
                .get_mut(pos..)
                .and_then(|s| s.first_chunk_mut::<32>())
        {
            let (c0, c1) = unpack_u12_pair(triple);
            let e0 = entries[c0 & mask];
            let e1 = entries[c1 & mask];
            e0.write_16(&mut win[0..16]);
            let p1 = e0.inline_len();
            e1.write_16(&mut win[p1..p1 + 16]);
            pos += p1 + e1.inline_len();
            byte_off += 3;
            ti += 2;
        }
    }
    while ti < end && pos + 16 <= target.len() {
        let code = read_u12_token(payload, ti) & mask;
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            e.write_16(&mut target[pos..pos + 16]);
            pos += e.inline_len();
        } else {
            let p = table.phrase(code);
            target[pos..pos + p.len()].copy_from_slice(p);
            pos += p.len();
        }
        ti += 1;
    }
    while ti < end {
        let code = read_u12_token(payload, ti) & mask;
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            let len = e.inline_len();
            let take = len.min(target.len() - pos);
            e.write_exact(&mut target[pos..], take);
            pos += take;
        } else {
            let p = table.phrase(code);
            let take = p.len().min(target.len() - pos);
            target[pos..pos + take].copy_from_slice(&p[..take]);
            pos += take;
        }
        ti += 1;
    }
    pos
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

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
                    let _ = table.decode_u8_stream(SimdEmitter(simd), &tokens, &mut single);
                });
                assert_eq!(&single[..expected.len()], expected.as_slice());

                if extra >= 16 {
                    let mut ra = vec![0x5Au8; expected.len() + extra];
                    let rw = table.decode_random_access_tokens(&payload, 5..5 + count, &mut ra);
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
        for (width, phrase_count) in [
            (SymbolWidth::U8, 40usize),
            (SymbolWidth::U9, 320usize),
            (SymbolWidth::U10, 600usize),
            (SymbolWidth::U11, 1100usize),
            (SymbolWidth::U12, 320usize),
        ] {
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
                let compressed = pack_test_codes(width, &codes);

                let mut out = vec![0xAAu8; expected.len()];
                table.decode_random_access_tokens(&compressed, 0..count, &mut out);
                assert_eq!(out, expected);

                // Exercise `decode_prefix_exact` across boundary prefix lengths (including mid-phrase).
                let max_check = expected.len().min(40);
                for prefix_len in (0..=max_check).chain([expected.len()]) {
                    let mut prefix_buf = vec![0xCCu8; prefix_len + 8];
                    let written = table.decode_prefix_exact(
                        &compressed,
                        0..count,
                        &mut prefix_buf[..prefix_len],
                    );
                    assert_eq!(written, prefix_len);
                    assert_eq!(&prefix_buf[..prefix_len], &expected[..prefix_len]);
                    // Sentinel bytes past `prefix_len` must remain untouched.
                    assert!(prefix_buf[prefix_len..].iter().all(|&b| b == 0xCC));
                }
            }
        }
    }

    struct LpStreamFixture {
        table: SymbolTable,
        payload: Vec<u8>,
        expected: Vec<u8>,
        row_tok_ends: Vec<u32>,
        row_byte_ends: Vec<u32>,
        tok_count: u32,
    }

    fn build_lp_stream_fixture(
        width: SymbolWidth,
        body_count: usize,
        lp_list: &[&[u8]],
    ) -> LpStreamFixture {
        let phrases: Vec<Vec<u8>> = (0..body_count)
            .map(|i| {
                (0..(i % 16) + 1)
                    .map(|j| b'a' + narrow::<u8, _>((i * 7 + j * 5) % 26))
                    .collect()
            })
            .collect();
        let cap = symbol_table_capacity(width, body_count + lp_list.len());
        let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
        for (i, p) in phrases.iter().enumerate() {
            lens_pad[i] = narrow(p.len());
            table16[i][..p.len()].copy_from_slice(p);
        }
        let mut lp_offsets = vec![0u32];
        let mut lp_bytes = Vec::new();
        for &p in lp_list {
            lp_bytes.extend_from_slice(p);
            lp_offsets.push(narrow(lp_bytes.len()));
        }
        let table = SymbolTable::new_with_long_prefixes(
            width,
            lens_pad,
            table16,
            narrow(body_count),
            16,
            (lp_offsets, lp_bytes),
        );

        let mut codes = Vec::new();
        let mut row_tok_ends = vec![0u32];
        let mut row_byte_ends = vec![0u32];
        let mut expected = Vec::new();
        for r in 0..160usize {
            if r % 4 != 3 {
                let lp_idx = r % lp_list.len();
                codes.push(body_count + lp_idx);
                expected.extend_from_slice(lp_list[lp_idx]);
            }
            let body_toks = match r % 5 {
                0 => 0,  // exact LongPrefix-only row
                1 => 1,  // 1 LP + 1 body
                2 => 3,  // short row
                3 => 18, // long body-only run triggering 128B quads
                _ => 7,
            };
            for t in 0..body_toks {
                let c = (r * 13 + t * 7) % body_count;
                codes.push(c);
                expected.extend_from_slice(&phrases[c]);
            }
            row_tok_ends.push(narrow(codes.len()));
            row_byte_ends.push(narrow(expected.len()));
        }
        let payload = pack_test_codes(width, &codes);
        LpStreamFixture {
            table,
            payload,
            expected,
            row_tok_ends,
            row_byte_ends,
            tok_count: narrow(codes.len()),
        }
    }

    fn pack_test_codes(width: SymbolWidth, codes: &[usize]) -> Vec<u8> {
        let w: u32 = narrow(width.bits());
        if w == 8 {
            return codes.iter().map(|&c| narrow::<u8, _>(c)).collect();
        }
        let mut out = Vec::with_capacity((codes.len() * width.bits()).div_ceil(8));
        let mut acc = 0u64;
        let mut bits = 0u32;
        for &c in codes {
            acc |= (c as u64) << bits;
            bits += w;
            while bits >= 8 {
                out.push((acc & 0xFF) as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            out.push((acc & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn two_half_long_prefix_matches_reference_u8_and_u12() {
        let lp_list: [&[u8]; 3] = [
            b"https://service.example.org/v1/",
            b"arn:aws:lambda:us-west-2:123456789012:function:",
            &[b'Q'; 96],
        ];
        for (width, body_count) in [(SymbolWidth::U8, 48usize), (SymbolWidth::U12, 300usize)] {
            let fx = build_lp_stream_fixture(width, body_count, &lp_list);
            let tok_count = fx.tok_count as usize;
            let mut single_out = vec![0xA5u8; fx.expected.len()];
            dispatch!(Level::new(), simd => {
                fx.table.decode_tokens_long_prefix_simd(
                    simd,
                    &fx.payload,
                    0..tok_count,
                    &mut single_out,
                );
            });
            assert_eq!(single_out, fx.expected);

            // Also verify odd-start single-stream LP decoding (tests `peel_odd_u12_start`).
            for start_row in [1usize, 2, 3] {
                let ts = fx.row_tok_ends[start_row] as usize;
                let bs = fx.row_byte_ends[start_row] as usize;
                let mut slice_out = vec![0xA5u8; fx.expected.len() - bs];
                dispatch!(Level::new(), simd => {
                    fx.table.decode_tokens_long_prefix_simd(
                        simd,
                        &fx.payload,
                        ts..tok_count,
                        &mut slice_out,
                    );
                });
                assert_eq!(slice_out, &fx.expected[bs..]);
            }

            for shift in [0usize, 1, 2, 3] {
                let mid = 80 + shift;
                let mut h_out = vec![0x5Au8; fx.expected.len()];
                let om = fx.row_byte_ends[mid] as usize;
                let tm = fx.row_tok_ends[mid] as usize;
                let (out0, out1) = h_out.split_at_mut(om);
                dispatch!(Level::new(), simd => {
                    fx.table.decode_two_half_long_prefix(
                        simd,
                        &fx.payload,
                        [(0..tm, out0), (tm..tok_count, out1)],
                    );
                });
                assert_eq!(h_out, fx.expected, "width={width:?} shift={shift}");
            }
        }
    }

    #[test]
    fn copy_long_prefix_simd_covers_all_length_boundaries() {
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 272] {
            let src: Vec<u8> = (0..len).map(|i| narrow((i * 37 + 13) & 0xFF)).collect();
            let mut dst = vec![0xA5u8; len + 8];
            dispatch!(Level::new(), simd => {
                copy_simd_inline(simd, &src, &mut dst[..len]);
            });
            assert_eq!(&dst[..len], src.as_slice(), "len={len}");
            assert!(
                dst[len..].iter().all(|&b| b == 0xA5),
                "sentinel overwritten for len={len}"
            );
        }
    }

    fn assert_two_half_slice(
        table: &SymbolTable,
        payload: &[u8],
        byte_offs: &[usize],
        expected: &[u8],
        splits: [usize; 3],
        has_lp: bool,
    ) {
        let [t0, t1, t2] = splits;
        let slice_expected = &expected[byte_offs[t0]..byte_offs[t2]];
        let mut out = vec![0x5Au8; slice_expected.len()];
        let o1 = byte_offs[t1] - byte_offs[t0];
        let (s0, s1) = out.split_at_mut(o1);
        dispatch!(Level::new(), simd => {
            let halves = [(t0..t1, s0), (t1..t2, s1)];
            if has_lp {
                table.decode_two_half_long_prefix(simd, payload, halves);
            } else {
                table.decode_two_half(simd, payload, halves);
            }
        });
        assert_eq!(out, slice_expected, "splits={splits:?} has_lp={has_lp}");
    }

    #[test]
    fn two_half_odd_start_peel_all_parities_and_compact_tables() {
        // Cover U8 (`len_max <= 8`, `len_max = 16`), U12 `N = 1024` (`len_max <= 8`, `len_max = 16`),
        // and U12 `N = 4096` with max 65_536-byte packed table (`off` up to 65_520 > 32_768).
        for (width, phrase_count, len_max) in [
            (SymbolWidth::U8, 128usize, 8usize),
            (SymbolWidth::U8, 128, 16),
            (SymbolWidth::U12, 300, 8),
            (SymbolWidth::U12, 300, 16),
            (SymbolWidth::U12, 4096, 8),
            (SymbolWidth::U12, 4096, 16),
        ] {
            let phrases: Vec<Vec<u8>> = (0..phrase_count)
                .map(|i| {
                    let len = if phrase_count == 4096 && len_max == 16 {
                        16
                    } else {
                        (i % len_max) + 1
                    };
                    (0..len)
                        .map(|j| b'a' + narrow::<u8, _>((i * 11 + j * 5) % 26))
                        .collect()
                })
                .collect();
            let cap = symbol_table_capacity(width, phrase_count);
            let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
            for (i, p) in phrases.iter().enumerate() {
                lens_pad[i] = narrow(p.len());
                table16[i][..p.len()].copy_from_slice(p);
            }
            let table = SymbolTable::new(
                width,
                lens_pad,
                table16,
                narrow(phrase_count),
                narrow(len_max),
            );
            let codes: Vec<usize> = (0..260usize)
                .map(|i| {
                    if i % 7 == 0 {
                        phrase_count - 1 - (i % 13)
                    } else {
                        (i * 37 + 3) % phrase_count
                    }
                })
                .collect();
            let mut byte_offs = vec![0usize];
            let mut expected = Vec::new();
            for &c in &codes {
                expected.extend_from_slice(&phrases[c]);
                byte_offs.push(expected.len());
            }
            let payload = pack_test_codes(width, &codes);

            // Verify single-stream `decode_tokens_simd` (exercises `len_max <= 8` 8B GPR store).
            let mut single = vec![0xA5u8; expected.len()];
            dispatch!(Level::new(), simd => {
                table.decode_tokens_simd(simd, &payload, 0..codes.len(), &mut single);
            });
            assert_eq!(
                single, expected,
                "single-stream width={width:?} n={phrase_count} len_max={len_max}"
            );

            // Exhaust all 4 start-parity combinations: (even, even), (even, odd), (odd, even), (odd, odd).
            for parity_mask in 0..4usize {
                let splits = [parity_mask & 1, 128 + ((parity_mask >> 1) & 1), codes.len()];
                assert_two_half_slice(&table, &payload, &byte_offs, &expected, splits, false);
            }
            // Degenerate short/empty odd-start halves (`< 16 B` without slop).
            for splits in [[1, 2, 5], [1, 1, 5], [1, 5, 5], [1, 2, 3]] {
                assert_two_half_slice(&table, &payload, &byte_offs, &expected, splits, false);
            }
        }
    }

    #[test]
    fn two_half_per_half_lp_and_all_parities() {
        let lp0: &[u8] = b"https://cdn.example.com/assets/v2/";
        for (width, body_count) in [
            (SymbolWidth::U8, 120usize),
            (SymbolWidth::U12, 300),
            (SymbolWidth::U12, 1100),
        ] {
            let cap = symbol_table_capacity(width, body_count + 1);
            let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
            for i in 0..body_count {
                let len = (i % 16) + 1;
                lens_pad[i] = narrow(len);
                for (j, slot) in table16[i].iter_mut().enumerate().take(len) {
                    *slot = b'a' + narrow::<u8, _>((i * 5 + j * 3) % 26);
                }
            }
            let table = SymbolTable::new_with_long_prefixes(
                width,
                lens_pad,
                table16,
                narrow(body_count),
                16,
                (vec![0, narrow(lp0.len())], lp0.to_vec()),
            );

            // Test LP tokens ONLY in half 0, ONLY in half 1, mixed across both halves, and dense
            // consecutive / unaligned LP patterns (so token-0 LP peeling, both-clean interleaved
            // quads, and per-half fast/slow quads all execute).
            for lp_half in [0usize, 1, 2, 3] {
                let mut codes = Vec::new();
                for h in 0..2usize {
                    for i in 0..80usize {
                        let emit_lp = match lp_half {
                            0 => h == 0 && i % 5 == 0,
                            1 => h == 1 && i % 5 == 0,
                            2 => i % 9 == (h * 4),
                            _ => i % 6 == 0 || i % 6 == 1 || i % 7 == (h + 2),
                        };
                        codes.push(if emit_lp {
                            body_count
                        } else {
                            (h * 211 + i * 17) % body_count
                        });
                    }
                }
                let mut byte_offs = vec![0usize];
                let mut expected = Vec::new();
                for &c in &codes {
                    expected.extend_from_slice(table.any_phrase(c));
                    byte_offs.push(expected.len());
                }
                let payload = pack_test_codes(width, &codes);
                for parity_mask in 0..4usize {
                    let splits = [parity_mask & 1, 80 + ((parity_mask >> 1) & 1), codes.len()];
                    assert_two_half_slice(&table, &payload, &byte_offs, &expected, splits, true);
                }
            }
        }
    }

    #[test]
    fn u12_reload_from_wire_width_and_tier_transitions() {
        use crate::util::wire::WireReader;

        let lp0: &[u8] = b"https://cdn.example.com/assets/v2/";
        let body_count = 1100usize;
        let cap = symbol_table_capacity(SymbolWidth::U12, body_count + 1);
        let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
        for i in 0..body_count {
            let len = (i % 16) + 1;
            lens_pad[i] = narrow(len);
            for (j, slot) in table16[i].iter_mut().enumerate().take(len) {
                *slot = b'a' + narrow::<u8, _>((i * 5 + j * 3) % 26);
            }
        }
        let table = SymbolTable::new_with_long_prefixes(
            SymbolWidth::U12,
            lens_pad,
            table16,
            narrow(body_count),
            16,
            (vec![0, narrow(lp0.len())], lp0.to_vec()),
        );
        // Verify `reload_from_wire` reusing one `SymbolTable` across U12(4096) -> U8 -> U12(1024) -> empty -> U12(4096).
        let mut wire_u12_4k = Vec::new();
        table.write_wire(&mut wire_u12_4k);
        let mut reused = SymbolTable::empty();
        reused
            .reload_from_wire(&mut WireReader::new(&wire_u12_4k))
            .expect("reload U12 4K");
        assert_eq!(reused, table);
        reused
            .reload_from_wire(&mut WireReader::new(&[
                2, 0, 0, 3, 1, 3, b'x', b'a', b'b', b'c',
            ]))
            .expect("reload U8");
        assert_eq!(
            (reused.width(), reused.phrase(1)),
            (SymbolWidth::U8, &b"abc"[..])
        );
        reused
            .reload_from_wire(&mut WireReader::new(&[2, 0, 1, 2, 2, 1, b'h', b'i', b'!']))
            .expect("reload U12 1K");
        assert_eq!(
            (reused.table_capacity(), reused.phrase(0)),
            (1024, &b"hi"[..])
        );
        reused
            .reload_from_wire(&mut WireReader::new(&[0, 0]))
            .expect("reload empty");
        assert_eq!(reused.table_capacity(), 0);
        reused
            .reload_from_wire(&mut WireReader::new(&wire_u12_4k))
            .expect("reload U12 4K again");
        assert_eq!(reused, table);
    }
}
