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
use crate::util::slop::{PreloadedPrefix, copy_simd_inline};
use crate::util::u64_to_usize;

/// Mask applied to every phrase length before it advances an output offset. Lengths are at most
/// `PHRASE_LEN_MAX` (16), so the mask is a no-op on valid tables, but it lets LLVM prove each
/// advance is below 32: three advances plus a 16-byte store stay inside a 128-byte window
/// (`3 * 31 + 16 <= 128`), so the copies compile without bounds checks.
const PHRASE_LEN_BOUND_MASK: u8 = 31;
const _: () = assert!(PHRASE_LEN_MAX <= PHRASE_LEN_BOUND_MASK);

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
                decode_prefix_body(self.u8_codec(), payload, rest_tokens, target_rest)
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    decode_prefix_body(
                        self.u12_codec::<N, BYTES_LEN, OFF_MASK>(),
                        payload,
                        rest_tokens,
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
            decode_head16_with_codec(
                self.u8_codec(),
                payload,
                (first_tok, rest_tokens, want),
                buf,
            );
        } else {
            dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                decode_head16_with_codec(
                    self.u12_codec::<N, BYTES_LEN, OFF_MASK>(),
                    payload,
                    (first_tok, rest_tokens, want),
                    buf,
                );
            });
        }
    }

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
                        decode_lp_tail_stream(simd, self.u8_codec(), payload, tokens, target);
                    }
                    SymbolWidth::U12 => {
                        dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                            decode_lp_tail_stream(
                                simd,
                                self.u12_codec::<N, BYTES_LEN, OFF_MASK>(),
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
        match self.width {
            SymbolWidth::U8 => {
                self.decode_prefixed_direct_codec::<S, HAS_LP, U8CodecSpec>(
                    simd,
                    (payload, cp),
                    out,
                    next_group,
                );
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    self.decode_prefixed_direct_codec::<S, HAS_LP, U12CodecSpec<N, BYTES_LEN, OFF_MASK>>(
                        simd,
                        (payload, cp),
                        out,
                        next_group,
                    );
                });
            }
        }
    }

    #[inline]
    fn decode_prefixed_direct_codec<S: Simd, const HAS_LP: bool, Spec: SymCodecSpec>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        out: (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        if self.len_max <= 8 {
            decode_prefixed_direct_inner::<S, HAS_LP, Spec, Store64>(
                self,
                simd,
                Store64,
                (payload, cp),
                out,
                next_group,
            );
        } else {
            decode_prefixed_direct_inner::<S, HAS_LP, Spec, Store128<S>>(
                self,
                simd,
                Store128(simd),
                (payload, cp),
                out,
                next_group,
            );
        }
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

    /// Unified single-stream decoder across `U8` and `U12` tiers, parameterized over scalar vs.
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
            SymbolWidth::U8 => {
                decode_stream_codec(self.u8_codec(), emitter, payload, tokens, target)
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    decode_stream_codec(
                        self.u12_codec::<N, BYTES_LEN, OFF_MASK>(),
                        emitter,
                        payload,
                        tokens,
                        target,
                    )
                })
            }
        }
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
            SymbolWidth::U8 => {
                decode_four_quarter_codec::<S, U8CodecSpec>(self, simd, payload, quarters)
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    decode_four_quarter_codec::<S, U12CodecSpec<N, BYTES_LEN, OFF_MASK>>(
                        self,
                        simd,
                        payload,
                        quarters,
                    );
                });
            }
        }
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
        assert!(
            halves[0].0.start <= halves[0].0.end && halves[1].0.start <= halves[1].0.end,
            "decode_two_half requires non-inverted token ranges"
        );
        if self.body_count == 0 || halves.iter().all(|(t, _)| t.is_empty()) {
            return;
        }
        match self.width {
            SymbolWidth::U8 => decode_two_half_codec::<S, U8CodecSpec>(self, simd, payload, halves),
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    decode_two_half_codec::<S, U12CodecSpec<N, BYTES_LEN, OFF_MASK>>(
                        self,
                        simd,
                        payload,
                        halves,
                    );
                });
            }
        }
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
        assert!(
            halves[0].0.start <= halves[0].0.end && halves[1].0.start <= halves[1].0.end,
            "decode_two_half_long_prefix requires non-inverted token ranges"
        );
        if self.body_count == 0 || halves.iter().all(|(t, _)| t.is_empty()) {
            return;
        }
        match self.width {
            SymbolWidth::U8 => {
                decode_two_half_lp_codec::<S, U8CodecSpec>(self, simd, payload, halves)
            }
            SymbolWidth::U12 => {
                dispatch_u12_tier!(self.table_capacity(), (N, BYTES_LEN, OFF_MASK) => {
                    decode_two_half_lp_codec::<S, U12CodecSpec<N, BYTES_LEN, OFF_MASK>>(
                        self,
                        simd,
                        payload,
                        halves,
                    );
                });
            }
        }
    }

    #[inline(always)]
    fn u8_codec(&self) -> U8Codec<'_> {
        let (table, lens) = self.tables_u8();
        U8Codec {
            sym: self,
            table,
            lens,
        }
    }

    #[inline(always)]
    fn u12_codec<const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>(
        &self,
    ) -> U12Codec<'_, N, BYTES_LEN, OFF_MASK> {
        let (meta, dict_bytes) = self.tables_u12::<N, BYTES_LEN>();
        U12Codec {
            sym: self,
            meta,
            dict_bytes,
        }
    }
}

/// Fixed-width phrase copy strategy shared across `U8` and `U12` decoders: 8-byte GPR copies
/// (`Store64`, when `len_max <= 8`), 16-byte `u8x16` SIMD stores (`Store128`), or scalar 16-byte
/// copies (`StoreScalar128`).
trait CopyStore: Copy {
    const WIDTH: usize;
    fn copy_fixed(self, src: &[u8], dst: &mut [u8]);
}

#[derive(Clone, Copy)]
struct Store64;

impl CopyStore for Store64 {
    const WIDTH: usize = 8;

    #[inline(always)]
    fn copy_fixed(self, src: &[u8], dst: &mut [u8]) {
        dst[..8].copy_from_slice(&src[..8]);
    }
}

#[derive(Clone, Copy)]
struct Store128<S: Simd>(S);

impl<S: Simd> CopyStore for Store128<S> {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_fixed(self, src: &[u8], dst: &mut [u8]) {
        u8x16::from_slice(self.0, &src[..16]).store_slice(&mut dst[..16]);
    }
}

#[derive(Clone, Copy)]
struct StoreScalar128;

impl CopyStore for StoreScalar128 {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_fixed(self, src: &[u8], dst: &mut [u8]) {
        dst[..16].copy_from_slice(&src[..16]);
    }
}

/// 16-byte phrase store strategy for single-stream symbol decoding: scalar slice copies
/// (`ScalarEmitter`) or `u8x16` SIMD stores (`SimdEmitter`).
trait PhraseEmitter: Copy {
    type Store128: CopyStore;

    fn store_128(self) -> Self::Store128;
    fn copy_slice(self, src: &[u8], dst: &mut [u8]);
}

#[derive(Clone, Copy)]
struct ScalarEmitter;

impl PhraseEmitter for ScalarEmitter {
    type Store128 = StoreScalar128;

    #[inline(always)]
    fn store_128(self) -> Self::Store128 {
        StoreScalar128
    }

    #[inline(always)]
    fn copy_slice(self, src: &[u8], dst: &mut [u8]) {
        dst.copy_from_slice(src);
    }
}

#[derive(Clone, Copy)]
struct SimdEmitter<S: Simd>(S);

impl<S: Simd> PhraseEmitter for SimdEmitter<S> {
    type Store128 = Store128<S>;

    #[inline(always)]
    fn store_128(self) -> Self::Store128 {
        Store128(self.0)
    }

    #[inline(always)]
    fn copy_slice(self, src: &[u8], dst: &mut [u8]) {
        copy_simd_inline(self.0, src, dst);
    }
}

/// Width-specialized (`U8` or packed `U12`) table & stream view allowing single-stream, multi-way,
/// and `LongPrefix` decoders to share one monomorphized implementation with identical LLVM codegen.
trait SymCodec<'a>: Copy {
    type Entry: Copy;
    type QuadRef<'b>: Copy;

    /// Bytes loaded per 4-token quad (`4` for `U8`, `8` for `U12`).
    const QUAD_LOAD_BYTES: usize;
    /// Byte stride between consecutive 4-token quads (`4` for `U8`, `6` for `U12`).
    const QUAD_STEP_BYTES: usize;
    /// Trailing lookahead bytes beyond `max_quads * QUAD_STEP_BYTES` (`0` for `U8`, `2` for `U12`).
    const QUAD_OVERREAD: usize = Self::QUAD_LOAD_BYTES - Self::QUAD_STEP_BYTES;

    fn sym(self) -> &'a SymbolTable;
    fn read_token(self, payload: &[u8], token_index: usize) -> usize;
    fn token_byte_offset(self, token_index: usize) -> usize;
    fn avail_quads(self, payload_len: usize, start: usize, end: usize) -> usize;
    fn load_quad_at<'b>(self, payload: &'b [u8], token_index: usize) -> Option<Self::QuadRef<'b>>;
    fn load_even_quad_at<'b>(self, slice: &'b [u8], byte_off: usize) -> Option<Self::QuadRef<'b>>;
    fn unpack_quad(self, chunk: Self::QuadRef<'_>, token_index: usize) -> [usize; 4];
    fn unpack_quad_shifted(self, chunk: Self::QuadRef<'_>, bit_shift: usize) -> [usize; 4];
    fn unpack_even_quad(self, chunk: Self::QuadRef<'_>) -> [usize; 4];
    fn load_entry(self, code: usize) -> Self::Entry;
    fn store_entry<W: CopyStore>(self, store: W, entry: Self::Entry, dst: &mut [u8]);
    fn entry_len_bounded(self, entry: Self::Entry) -> usize;
    fn emit_16_scalar(self, code: usize, dst: &mut [u8]) -> usize;
    fn emit_16_or_exact_simd<S: Simd>(
        self,
        simd: S,
        code: usize,
        dst: &mut [u8],
        pos: usize,
    ) -> usize;
    fn phrase_exact(self, code: usize) -> &'a [u8];
    fn peel_odd_start<S: Simd>(
        self,
        simd: S,
        payload: &[u8],
        tokens: &mut Range<usize>,
        out: &mut &mut [u8],
    );
    fn assert_even_tail(self, tail: &Range<usize>);
}

#[derive(Clone, Copy)]
struct U8Codec<'a> {
    sym: &'a SymbolTable,
    table: &'a [[u8; 16]; 256],
    lens: &'a [u8; 256],
}

impl<'a> SymCodec<'a> for U8Codec<'a> {
    type Entry = usize;
    type QuadRef<'b> = &'b [u8; 4];

    const QUAD_LOAD_BYTES: usize = 4;
    const QUAD_STEP_BYTES: usize = 4;

    #[inline(always)]
    fn sym(self) -> &'a SymbolTable {
        self.sym
    }

    #[inline(always)]
    fn read_token(self, payload: &[u8], token_index: usize) -> usize {
        usize::from(payload[token_index])
    }

    #[inline(always)]
    fn token_byte_offset(self, token_index: usize) -> usize {
        token_index
    }

    #[inline(always)]
    fn avail_quads(self, _payload_len: usize, start: usize, end: usize) -> usize {
        (end - start) / 4
    }

    #[inline(always)]
    fn load_quad_at(self, payload: &[u8], token_index: usize) -> Option<&[u8; 4]> {
        payload
            .get(token_index..)
            .and_then(|s| s.first_chunk::<4>())
    }

    #[inline(always)]
    fn load_even_quad_at(self, slice: &[u8], byte_off: usize) -> Option<&[u8; 4]> {
        slice.get(byte_off..).and_then(|s| s.first_chunk::<4>())
    }

    #[inline(always)]
    fn unpack_quad(self, chunk: &[u8; 4], _token_index: usize) -> [usize; 4] {
        unpack_u8_quad(*chunk)
    }

    #[inline(always)]
    fn unpack_quad_shifted(self, chunk: &[u8; 4], _bit_shift: usize) -> [usize; 4] {
        unpack_u8_quad(*chunk)
    }

    #[inline(always)]
    fn unpack_even_quad(self, chunk: &[u8; 4]) -> [usize; 4] {
        unpack_u8_quad(*chunk)
    }

    #[inline(always)]
    fn load_entry(self, code: usize) -> usize {
        code
    }

    #[inline(always)]
    fn store_entry<W: CopyStore>(self, store: W, code: usize, dst: &mut [u8]) {
        store.copy_fixed(&self.table[code], dst);
    }

    #[inline(always)]
    fn entry_len_bounded(self, code: usize) -> usize {
        usize::from(self.lens[code] & PHRASE_LEN_BOUND_MASK)
    }

    #[inline(always)]
    fn emit_16_scalar(self, code: usize, dst: &mut [u8]) -> usize {
        // Trusted-stream mask: a no-op on valid U8 codes (`0..256`).
        let c = code & 0xFF;
        dst[..16].copy_from_slice(&self.table[c]);
        usize::from(self.lens[c])
    }

    #[inline(always)]
    fn emit_16_or_exact_simd<S: Simd>(
        self,
        simd: S,
        code: usize,
        dst: &mut [u8],
        pos: usize,
    ) -> usize {
        let len = usize::from(self.lens[code]);
        if let Some(chunk) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<16>()) {
            u8x16::from_slice(simd, &self.table[code]).store_slice(chunk);
        } else {
            dst[pos..pos + len].copy_from_slice(&self.table[code][..len]);
        }
        len
    }

    #[inline(always)]
    fn phrase_exact(self, code: usize) -> &'a [u8] {
        let len = usize::from(self.lens[code]);
        &self.table[code][..len]
    }

    #[inline(always)]
    fn peel_odd_start<S: Simd>(
        self,
        _simd: S,
        _payload: &[u8],
        _tokens: &mut Range<usize>,
        _out: &mut &mut [u8],
    ) {
    }

    #[inline(always)]
    fn assert_even_tail(self, _tail: &Range<usize>) {}
}

#[derive(Clone, Copy)]
struct U12Codec<'a, const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize> {
    sym: &'a SymbolTable,
    meta: &'a [u32; N],
    dict_bytes: &'a [u8; BYTES_LEN],
}

impl<'a, const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize> SymCodec<'a>
    for U12Codec<'a, N, BYTES_LEN, OFF_MASK>
{
    type Entry = u32;
    type QuadRef<'b> = &'b [u8; 8];

    const QUAD_LOAD_BYTES: usize = 8;
    const QUAD_STEP_BYTES: usize = 6;

    #[inline(always)]
    fn sym(self) -> &'a SymbolTable {
        self.sym
    }

    #[inline(always)]
    fn read_token(self, payload: &[u8], token_index: usize) -> usize {
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        read_u12_token(payload, token_index) & (N - 1)
    }

    #[inline(always)]
    fn token_byte_offset(self, token_index: usize) -> usize {
        u12_byte_offset(token_index)
    }

    #[inline(always)]
    fn avail_quads(self, payload_len: usize, start: usize, end: usize) -> usize {
        u12_avail_quads(payload_len, start, end)
    }

    #[inline(always)]
    fn load_quad_at(self, payload: &[u8], token_index: usize) -> Option<&[u8; 8]> {
        let bo = u12_byte_offset(token_index);
        payload.get(bo..).and_then(|s| s.first_chunk::<8>())
    }

    #[inline(always)]
    fn load_even_quad_at(self, slice: &[u8], byte_off: usize) -> Option<&[u8; 8]> {
        slice.get(byte_off..).and_then(|s| s.first_chunk::<8>())
    }

    #[inline(always)]
    fn unpack_quad(self, chunk: &[u8; 8], token_index: usize) -> [usize; 4] {
        unpack_u12_quad::<N>(*chunk, (token_index & 1) * 4)
    }

    #[inline(always)]
    fn unpack_quad_shifted(self, chunk: &[u8; 8], bit_shift: usize) -> [usize; 4] {
        unpack_u12_quad::<N>(*chunk, bit_shift)
    }

    #[inline(always)]
    fn unpack_even_quad(self, chunk: &[u8; 8]) -> [usize; 4] {
        unpack_u12_quad::<N>(*chunk, 0)
    }

    #[inline(always)]
    fn load_entry(self, code: usize) -> u32 {
        self.meta[code]
    }

    #[inline(always)]
    fn store_entry<W: CopyStore>(self, store: W, m: u32, dst: &mut [u8]) {
        let off = (m as usize) & OFF_MASK;
        store.copy_fixed(&self.dict_bytes[off..off + W::WIDTH], dst);
    }

    #[inline(always)]
    fn entry_len_bounded(self, m: u32) -> usize {
        (m >> U12_META_LEN_SHIFT) as usize
    }

    #[inline(always)]
    fn emit_16_scalar(self, code: usize, dst: &mut [u8]) -> usize {
        let m = self.meta[code & (N - 1)];
        let off = (m as usize) & OFF_MASK;
        dst[..16].copy_from_slice(&self.dict_bytes[off..off + 16]);
        (m >> U12_META_LEN_SHIFT) as usize
    }

    #[inline(always)]
    fn emit_16_or_exact_simd<S: Simd>(
        self,
        simd: S,
        code: usize,
        dst: &mut [u8],
        pos: usize,
    ) -> usize {
        let m = self.meta[code];
        let off = (m as usize) & OFF_MASK;
        let len = (m >> U12_META_LEN_SHIFT) as usize;
        if let Some(chunk) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<16>()) {
            u8x16::from_slice(simd, &self.dict_bytes[off..off + 16]).store_slice(chunk);
        } else {
            dst[pos..pos + len].copy_from_slice(&self.dict_bytes[off..off + len]);
        }
        len
    }

    #[inline(always)]
    fn phrase_exact(self, code: usize) -> &'a [u8] {
        let m = self.meta[code];
        let off = (m as usize) & OFF_MASK;
        let len = (m >> U12_META_LEN_SHIFT) as usize;
        &self.dict_bytes[off..off + len]
    }

    #[inline(always)]
    fn peel_odd_start<S: Simd>(
        self,
        simd: S,
        payload: &[u8],
        tokens: &mut Range<usize>,
        out: &mut &mut [u8],
    ) {
        if tokens.start >= tokens.end || (tokens.start & 1) == 0 {
            return;
        }
        let code = self.read_token(payload, tokens.start);
        let len = self.emit_16_or_exact_simd(simd, code, out, 0);
        tokens.start += 1;
        let slice = std::mem::take(out);
        *out = &mut slice[len..];
    }

    #[inline(always)]
    fn assert_even_tail(self, tail: &Range<usize>) {
        assert!(
            tail.is_empty() || (tail.start & 1) == 0,
            "peeled U12 lanes plus whole 4-token quads leave even tail starts"
        );
    }
}

#[inline(never)]
fn decode_prefixed_direct_inner<S: Simd, const HAS_LP: bool, Spec: SymCodecSpec, W: CopyStore>(
    sym: &SymbolTable,
    simd: S,
    store: W,
    (payload, cp): (&[u8], &[u8]),
    (output, row_offsets): (&mut [u8], &[u32]),
    mut next_group: impl FnMut(&mut [usize; 65]) -> usize,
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
                    if row_end <= body_start || sym.body_count == 0 {
                        continue;
                    }
                    let toks = tok_offs[idx]..tok_offs[idx + 1];
                    if toks.is_empty() {
                        continue;
                    }
                    let (lp_written, rest_tokens) = if HAS_LP {
                        sym.decode_prefix_long_token0(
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
                    // Bind inside the per-row call so `(meta, dict_bytes)` stay in registers
                    // across the quad loop instead of spilling across `next_group`.
                    let codec = Spec::bind(sym);
                    let _ = decode_stream_store(
                        codec,
                        store,
                        payload,
                        rest_tokens,
                        &mut output[body_start + lp_written..],
                    );
                }
            }
        },
    );
}

#[inline(always)]
fn decode_head16_with_codec<'a, C: SymCodec<'a>>(
    codec: C,
    payload: &[u8],
    (first_tok, rest_tokens, want): (usize, Range<usize>, usize),
    buf: &mut [u8; 32],
) {
    let sym = codec.sym();
    let mut pos = if sym.has_long_prefixes() && first_tok >= usize::from(sym.body_count) {
        let phrase = sym.long_prefix(first_tok - usize::from(sym.body_count));
        let take = phrase.len().min(want);
        buf[..take].copy_from_slice(&phrase[..take]);
        take
    } else {
        codec.emit_16_scalar(first_tok, buf)
    };
    if pos >= want || rest_tokens.is_empty() {
        return;
    }
    let mut ti = rest_tokens.start;
    while ti < rest_tokens.end {
        let code = codec.read_token(payload, ti);
        pos += codec.emit_16_scalar(code, &mut buf[pos..]);
        ti += 1;
        if pos >= want {
            break;
        }
    }
}

#[inline]
fn decode_prefix_body<'a, C: SymCodec<'a>>(
    codec: C,
    payload: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
) -> usize {
    let mut token_index = tokens.start;
    let token_end = tokens.end;
    let mut position = 0usize;
    while token_index < token_end && position + 16 <= target.len() {
        let code = codec.read_token(payload, token_index);
        position += codec.emit_16_scalar(code, &mut target[position..]);
        token_index += 1;
    }
    while token_index < token_end && position < target.len() {
        let code = codec.read_token(payload, token_index);
        let phrase = codec.phrase_exact(code);
        let take = phrase.len().min(target.len() - position);
        target[position..position + take].copy_from_slice(&phrase[..take]);
        position += take;
        token_index += 1;
    }
    position
}

/// Emit 4 phrases into a proven 128B output window (zero bounds checks).
/// Written straight-line (not `for i in 0..4`) so LLVM sees constant SSA range bounds
/// `0 <= off <= 3 * 31 = 93` and statically elides all 4 slice bounds checks.
#[inline(always)]
fn emit_quad<'a, C: SymCodec<'a>, W: CopyStore>(
    codec: C,
    store: W,
    [c0, c1, c2, c3]: [usize; 4],
    window: &mut [u8; 128],
) -> usize {
    let e0 = codec.load_entry(c0);
    codec.store_entry(store, e0, &mut window[0..W::WIDTH]);
    let p1 = codec.entry_len_bounded(e0);

    let e1 = codec.load_entry(c1);
    codec.store_entry(store, e1, &mut window[p1..p1 + W::WIDTH]);
    let p2 = p1 + codec.entry_len_bounded(e1);

    let e2 = codec.load_entry(c2);
    codec.store_entry(store, e2, &mut window[p2..p2 + W::WIDTH]);
    let p3 = p2 + codec.entry_len_bounded(e2);

    let e3 = codec.load_entry(c3);
    codec.store_entry(store, e3, &mut window[p3..p3 + W::WIDTH]);
    p3 + codec.entry_len_bounded(e3)
}

/// Emit 4 phrases per lane across two disjoint 128B windows, interleaving `k = 0..4` across both
/// lanes for 2-way ILP with 0 register spills on ARM64 and x86_64.
/// Written straight-line so LLVM statically proves `0 <= p <= 93` and elides every bounds check.
#[inline(always)]
fn emit_quad_interleaved2<'a, C: SymCodec<'a>, W: CopyStore>(
    codec: C,
    store: W,
    (c0, c1): ([usize; 4], [usize; 4]),
    (w0, w1): (&mut [u8; 128], &mut [u8; 128]),
) -> (usize, usize) {
    let (a0, b0) = (codec.load_entry(c0[0]), codec.load_entry(c1[0]));
    codec.store_entry(store, a0, &mut w0[0..W::WIDTH]);
    codec.store_entry(store, b0, &mut w1[0..W::WIDTH]);
    let mut p0 = codec.entry_len_bounded(a0);
    let mut p1 = codec.entry_len_bounded(b0);

    let (a1, b1) = (codec.load_entry(c0[1]), codec.load_entry(c1[1]));
    codec.store_entry(store, a1, &mut w0[p0..p0 + W::WIDTH]);
    codec.store_entry(store, b1, &mut w1[p1..p1 + W::WIDTH]);
    p0 += codec.entry_len_bounded(a1);
    p1 += codec.entry_len_bounded(b1);

    let (a2, b2) = (codec.load_entry(c0[2]), codec.load_entry(c1[2]));
    codec.store_entry(store, a2, &mut w0[p0..p0 + W::WIDTH]);
    codec.store_entry(store, b2, &mut w1[p1..p1 + W::WIDTH]);
    p0 += codec.entry_len_bounded(a2);
    p1 += codec.entry_len_bounded(b2);

    let (a3, b3) = (codec.load_entry(c0[3]), codec.load_entry(c1[3]));
    codec.store_entry(store, a3, &mut w0[p0..p0 + W::WIDTH]);
    codec.store_entry(store, b3, &mut w1[p1..p1 + W::WIDTH]);
    (
        p0 + codec.entry_len_bounded(a3),
        p1 + codec.entry_len_bounded(b3),
    )
}

/// Unified single-stream decoder selecting 8B GPR stores when `len_max <= 8` or `E::Store128`.
#[inline(always)]
fn decode_stream_codec<'a, C: SymCodec<'a>, E: PhraseEmitter>(
    codec: C,
    emitter: E,
    payload: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
) -> usize {
    if tokens.is_empty() || codec.sym().body_count == 0 {
        return 0;
    }
    if codec.sym().len_max <= 8 {
        decode_stream_store(codec, Store64, payload, tokens, target)
    } else {
        decode_stream_store(codec, emitter.store_128(), payload, tokens, target)
    }
}

#[inline(always)]
fn decode_stream_store<'a, C: SymCodec<'a>, W: CopyStore>(
    codec: C,
    store: W,
    payload: &[u8],
    Range {
        start: mut token_index,
        end: mut token_end,
    }: Range<usize>,
    target: &mut [u8],
) -> usize {
    let payload = if C::QUAD_STEP_BYTES == 4 {
        let slice = &payload[token_index..token_end];
        token_end -= token_index;
        token_index = 0;
        slice
    } else {
        payload
    };
    let bit_shift = (token_index & 1) * 4;
    let mut byte_offset = codec.token_byte_offset(token_index);
    let mut position = 0usize;
    while token_index + 4 <= token_end
        && let Some(chunk) = codec.load_even_quad_at(payload, byte_offset)
        && let Some(window) = target
            .get_mut(position..)
            .and_then(|slice| slice.first_chunk_mut::<128>())
    {
        position += emit_quad(
            codec,
            store,
            codec.unpack_quad_shifted(chunk, bit_shift),
            window,
        );
        byte_offset += C::QUAD_STEP_BYTES;
        token_index += 4;
    }
    while token_index < token_end && position + W::WIDTH <= target.len() {
        let code = codec.read_token(payload, token_index);
        let e = codec.load_entry(code);
        codec.store_entry(store, e, &mut target[position..position + W::WIDTH]);
        position += codec.entry_len_bounded(e);
        token_index += 1;
    }
    while token_index < token_end {
        let phrase = codec.sym().phrase(codec.read_token(payload, token_index));
        target[position..position + phrase.len()].copy_from_slice(phrase);
        position += phrase.len();
        token_index += 1;
    }
    position
}

/// Zero-sized codec selector so `#[inline(never)]` SIMD entrypoints take only `&SymbolTable`
/// (1 pointer register) instead of passing a 24-byte `SymCodec` struct through the ABI.
trait SymCodecSpec {
    type Codec<'a>: SymCodec<'a>;
    fn bind(sym: &SymbolTable) -> Self::Codec<'_>;
}

struct U8CodecSpec;
impl SymCodecSpec for U8CodecSpec {
    type Codec<'a> = U8Codec<'a>;

    #[inline(always)]
    fn bind(sym: &SymbolTable) -> U8Codec<'_> {
        sym.u8_codec()
    }
}

struct U12CodecSpec<const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize>;
impl<const N: usize, const BYTES_LEN: usize, const OFF_MASK: usize> SymCodecSpec
    for U12CodecSpec<N, BYTES_LEN, OFF_MASK>
{
    type Codec<'a> = U12Codec<'a, N, BYTES_LEN, OFF_MASK>;

    #[inline(always)]
    fn bind(sym: &SymbolTable) -> U12Codec<'_, N, BYTES_LEN, OFF_MASK> {
        sym.u12_codec::<N, BYTES_LEN, OFF_MASK>()
    }
}

/// 4-quarter body-only `fearless_simd` decoder monomorphized per `(S, Spec)`.
#[inline(never)]
fn decode_four_quarter_codec<S: Simd, Spec: SymCodecSpec>(
    sym: &SymbolTable,
    simd: S,
    payload: &[u8],
    mut quarters: [(Range<usize>, &mut [u8]); 4],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let codec = Spec::bind(sym);
            for (tokens, out) in &mut quarters {
                codec.peel_odd_start(simd, payload, tokens, out);
            }
            let [(t0, o0), (t1, o1), (t2, o2), (t3, o3)] = quarters;
            let max_quads = codec
                .avail_quads(payload.len(), t0.start, t0.end)
                .min(codec.avail_quads(payload.len(), t1.start, t1.end))
                .min(codec.avail_quads(payload.len(), t2.start, t2.end))
                .min(codec.avail_quads(payload.len(), t3.start, t3.end));
            let byte_starts = [
                codec.token_byte_offset(t0.start),
                codec.token_byte_offset(t1.start),
                codec.token_byte_offset(t2.start),
                codec.token_byte_offset(t3.start),
            ];
            let outs = [&mut *o0, &mut *o1, &mut *o2, &mut *o3];
            let (decoded_tokens, [off0, off1, off2, off3]) = if codec.sym().len_max <= 8 {
                decode_four_quarter_body_quads(
                    codec,
                    Store64,
                    payload,
                    (byte_starts, max_quads),
                    outs,
                )
            } else {
                decode_four_quarter_body_quads(
                    codec,
                    Store128(simd),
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
                codec.assert_even_tail(&tail);
                let _ =
                    decode_stream_codec(codec, SimdEmitter(simd), payload, tail, &mut out[off..]);
            }
        },
    );
}

/// 2-half body-only `fearless_simd` decoder monomorphized per `(S, Spec)`.
#[inline(never)]
fn decode_two_half_codec<S: Simd, Spec: SymCodecSpec>(
    sym: &SymbolTable,
    simd: S,
    payload: &[u8],
    mut halves: [(Range<usize>, &mut [u8]); 2],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let codec = Spec::bind(sym);
            for (tokens, out) in &mut halves {
                codec.peel_odd_start(simd, payload, tokens, out);
            }
            let [(t0, o0), (t1, o1)] = halves;
            let max_quads = codec
                .avail_quads(payload.len(), t0.start, t0.end)
                .min(codec.avail_quads(payload.len(), t1.start, t1.end));
            let byte_starts = [
                codec.token_byte_offset(t0.start),
                codec.token_byte_offset(t1.start),
            ];
            let outs = [&mut *o0, &mut *o1];
            let (decoded_tokens, [off0, off1]) = if codec.sym().len_max <= 8 {
                decode_two_half_body_quads(codec, Store64, payload, (byte_starts, max_quads), outs)
            } else {
                decode_two_half_body_quads(
                    codec,
                    Store128(simd),
                    payload,
                    (byte_starts, max_quads),
                    outs,
                )
            };
            for (tokens, out, off) in [(t0, o0, off0), (t1, o1, off1)] {
                let tail = tokens.start + decoded_tokens..tokens.end;
                codec.assert_even_tail(&tail);
                let _ =
                    decode_stream_codec(codec, SimdEmitter(simd), payload, tail, &mut out[off..]);
            }
        },
    );
}

#[inline(always)]
fn decode_two_half_body_quads<'a, C: SymCodec<'a>, W: CopyStore>(
    codec: C,
    store: W,
    payload: &[u8],
    (byte_starts, max_quads): ([usize; 2], usize),
    [mut o0, mut o1]: [&mut [u8]; 2],
) -> (usize, [usize; 2]) {
    if max_quads == 0 {
        return (0, [0; 2]);
    }
    let stream_len = max_quads * C::QUAD_STEP_BYTES + C::QUAD_OVERREAD;
    let s0 = &payload[byte_starts[0]..byte_starts[0] + stream_len];
    let s1 = &payload[byte_starts[1]..byte_starts[1] + stream_len];
    let orig_lens = [o0.len(), o1.len()];
    let mut in_off = 0usize;

    while in_off + C::QUAD_LOAD_BYTES <= stream_len {
        if o0.len().min(o1.len()) < 128 {
            break;
        }
        if let (Some(ch0), Some(ch1), Some(w0), Some(w1)) = (
            codec.load_even_quad_at(s0, in_off),
            codec.load_even_quad_at(s1, in_off),
            o0.first_chunk_mut::<128>(),
            o1.first_chunk_mut::<128>(),
        ) {
            let (a0, a1) = emit_quad_interleaved2(
                codec,
                store,
                (codec.unpack_even_quad(ch0), codec.unpack_even_quad(ch1)),
                (w0, w1),
            );
            o0 = &mut o0[a0..];
            o1 = &mut o1[a1..];
        }
        in_off += C::QUAD_STEP_BYTES;
    }
    (
        (in_off / C::QUAD_STEP_BYTES) * 4,
        [orig_lens[0] - o0.len(), orig_lens[1] - o1.len()],
    )
}

#[inline(always)]
fn decode_four_quarter_body_quads<'a, C: SymCodec<'a>, W: CopyStore>(
    codec: C,
    store: W,
    payload: &[u8],
    (byte_starts, max_quads): ([usize; 4], usize),
    [mut o0, mut o1, mut o2, mut o3]: [&mut [u8]; 4],
) -> (usize, [usize; 4]) {
    if max_quads == 0 {
        return (0, [0; 4]);
    }
    let stream_len = max_quads * C::QUAD_STEP_BYTES + C::QUAD_OVERREAD;
    let s0 = &payload[byte_starts[0]..byte_starts[0] + stream_len];
    let s1 = &payload[byte_starts[1]..byte_starts[1] + stream_len];
    let s2 = &payload[byte_starts[2]..byte_starts[2] + stream_len];
    let s3 = &payload[byte_starts[3]..byte_starts[3] + stream_len];
    let orig_lens = [o0.len(), o1.len(), o2.len(), o3.len()];
    let mut in_off = 0usize;

    while in_off + C::QUAD_LOAD_BYTES <= stream_len {
        if o0.len().min(o1.len()).min(o2.len()).min(o3.len()) < 128 {
            break;
        }
        let (Some(ch0), Some(ch1), Some(w0), Some(w1)) = (
            codec.load_even_quad_at(s0, in_off),
            codec.load_even_quad_at(s1, in_off),
            o0.first_chunk_mut::<128>(),
            o1.first_chunk_mut::<128>(),
        ) else {
            break;
        };
        let (a0, a1) = emit_quad_interleaved2(
            codec,
            store,
            (codec.unpack_even_quad(ch0), codec.unpack_even_quad(ch1)),
            (w0, w1),
        );
        o0 = &mut o0[a0..];
        o1 = &mut o1[a1..];

        let (Some(ch2), Some(ch3), Some(w2), Some(w3)) = (
            codec.load_even_quad_at(s2, in_off),
            codec.load_even_quad_at(s3, in_off),
            o2.first_chunk_mut::<128>(),
            o3.first_chunk_mut::<128>(),
        ) else {
            break;
        };
        let (a2, a3) = emit_quad_interleaved2(
            codec,
            store,
            (codec.unpack_even_quad(ch2), codec.unpack_even_quad(ch3)),
            (w2, w3),
        );
        o2 = &mut o2[a2..];
        o3 = &mut o3[a3..];
        in_off += C::QUAD_STEP_BYTES;
    }
    (
        (in_off / C::QUAD_STEP_BYTES) * 4,
        [
            orig_lens[0] - o0.len(),
            orig_lens[1] - o1.len(),
            orig_lens[2] - o2.len(),
            orig_lens[3] - o3.len(),
        ],
    )
}

/// 2-half `LongPrefix`-aware `fearless_simd` decoder monomorphized per `(S, Spec)`.
#[inline(never)]
fn decode_two_half_lp_codec<S: Simd, Spec: SymCodecSpec>(
    sym: &SymbolTable,
    simd: S,
    payload: &[u8],
    [(tokens0, out0), (tokens1, out1)]: [(Range<usize>, &mut [u8]); 2],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let codec = Spec::bind(sym);
            let ([tok0, tok1], [off0, off1]) = decode_two_half_lp_quads(
                simd,
                codec,
                payload,
                [tokens0.clone(), tokens1.clone()],
                [&mut *out0, &mut *out1],
            );
            decode_lp_tail_stream(simd, codec, payload, tok0..tokens0.end, &mut out0[off0..]);
            decode_lp_tail_stream(simd, codec, payload, tok1..tokens1.end, &mut out1[off1..]);
        },
    );
}

/// Run the 2-half `LongPrefix`-aware loop: runs interleaved 128B fast quads when all lanes are
/// body-only, and otherwise advances each LP half just past its LP token so the next iteration
/// aligns immediately on the new row's body tokens.
#[inline(always)]
fn decode_two_half_lp_quads<'a, S: Simd, C: SymCodec<'a>>(
    simd: S,
    codec: C,
    payload: &[u8],
    [tokens0, tokens1]: [Range<usize>; 2],
    [mut out0, mut out1]: [&mut [u8]; 2],
) -> ([usize; 2], [usize; 2]) {
    let body_count = usize::from(codec.sym().body_count);
    let store = Store128(simd);
    let orig_lens = [out0.len(), out1.len()];
    let mut tok0 = tokens0.start;
    let mut tok1 = tokens1.start;
    let end0 = tokens0.end;
    let end1 = tokens1.end;

    while tok0 + 4 <= end0 && tok1 + 4 <= end1 && out0.len().min(out1.len()) >= 128 {
        let (Some(ch0), Some(ch1)) = (
            codec.load_quad_at(payload, tok0),
            codec.load_quad_at(payload, tok1),
        ) else {
            break;
        };
        let c0 = codec.unpack_quad(ch0, tok0);
        let c1 = codec.unpack_quad(ch1, tok1);
        let clean0 = c0[0].max(c0[1]).max(c0[2].max(c0[3])) < body_count;
        let clean1 = c1[0].max(c1[1]).max(c1[2].max(c1[3])) < body_count;
        if clean0
            && clean1
            && let (Some(w0), Some(w1)) =
                (out0.first_chunk_mut::<128>(), out1.first_chunk_mut::<128>())
        {
            let (a0, a1) = emit_quad_interleaved2(codec, store, (c0, c1), (w0, w1));
            out0 = &mut out0[a0..];
            out1 = &mut out1[a1..];
            tok0 += 4;
            tok1 += 4;
        } else {
            tok0 += emit_lp_half(simd, codec, c0, clean0, &mut out0);
            tok1 += emit_lp_half(simd, codec, c1, clean1, &mut out1);
        }
    }
    (
        [tok0, tok1],
        [orig_lens[0] - out0.len(), orig_lens[1] - out1.len()],
    )
}

#[inline(always)]
fn emit_lp_half<'a, S: Simd, C: SymCodec<'a>>(
    simd: S,
    codec: C,
    codes: [usize; 4],
    clean: bool,
    out: &mut &mut [u8],
) -> usize {
    let (consumed, adv) = if clean && let Some(w) = out.first_chunk_mut::<128>() {
        (4, emit_quad(codec, Store128(simd), codes, w))
    } else {
        emit_lp_until_after_lp(simd, codec, codes, out)
    };
    let slice = std::mem::take(out);
    *out = &mut slice[adv..];
    consumed
}

/// Emit body tokens in `codes` up through the first `LongPrefix` token inline (no `simd.vectorize`
/// re-entry), returning `(tokens_consumed, bytes_written)` so the caller's next quad starts right
/// after the `LongPrefix` on the new row's body tokens.
#[inline(always)]
fn emit_lp_until_after_lp<'a, S: Simd, C: SymCodec<'a>>(
    simd: S,
    codec: C,
    codes: [usize; 4],
    out: &mut [u8],
) -> (usize, usize) {
    let body_count = usize::from(codec.sym().body_count);
    let mut written = 0usize;
    for (k, code) in codes.into_iter().enumerate() {
        emit_lp_or_body(simd, codec, code, out, &mut written);
        if code >= body_count {
            return (k + 1, written);
        }
    }
    (4, written)
}

/// Emit one token that may be either a body phrase (`code < body_count`) or a self-delimiting
/// token-0 `LongPrefix` (`code >= body_count`).
#[inline(always)]
fn emit_lp_or_body<'a, S: Simd, C: SymCodec<'a>>(
    simd: S,
    codec: C,
    code: usize,
    out: &mut [u8],
    pos: &mut usize,
) {
    let body_count = usize::from(codec.sym().body_count);
    let p = *pos;
    if code < body_count {
        *pos = p + codec.emit_16_or_exact_simd(simd, code, out, p);
    } else {
        let prefix = codec.sym().long_prefix(code - body_count);
        copy_simd_inline(simd, prefix, &mut out[p..p + prefix.len()]);
        *pos = p + prefix.len();
    }
}

/// Single-stream `LongPrefix`-aware SIMD decoder used by
/// [`SymbolTable::decode_tokens_long_prefix_simd`] and the 2-half `LongPrefix` tail.
#[inline(always)]
fn decode_lp_tail_stream<'a, S: Simd, C: SymCodec<'a>>(
    simd: S,
    codec: C,
    payload: &[u8],
    tokens: Range<usize>,
    mut target: &mut [u8],
) {
    if tokens.is_empty() {
        return;
    }
    let body_count = usize::from(codec.sym().body_count);
    let store = Store128(simd);
    let mut tok = tokens.start;
    let end = tokens.end;
    while tok + 4 <= end {
        let Some(chunk) = codec.load_quad_at(payload, tok) else {
            break;
        };
        let qc = codec.unpack_quad(chunk, tok);
        if qc[0].max(qc[1]).max(qc[2].max(qc[3])) < body_count
            && let Some(window) = target.first_chunk_mut::<128>()
        {
            let adv = emit_quad(codec, store, qc, window);
            target = &mut target[adv..];
            tok += 4;
        } else {
            let (consumed, written) = emit_lp_until_after_lp(simd, codec, qc, target);
            target = &mut target[written..];
            tok += consumed;
        }
    }
    let mut written = 0usize;
    for tok_idx in tok..end {
        let code = codec.read_token(payload, tok_idx);
        emit_lp_or_body(simd, codec, code, target, &mut written);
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
/// stay strictly inside `0..payload_len`: quad `k - 1` loads 8 bytes at `(k - 1) * 6`, requiring
/// `(k - 1) * 6 + 8 = k * 6 + 2 <= payload_len - byte_start`.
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
        let pos = match (self.width, all_inline) {
            (SymbolWidth::U8, true) => {
                decode_inline_tail::<true, true>(self, entries, payload, rest_tokens, dst)
            }
            (SymbolWidth::U8, false) => {
                decode_inline_tail::<false, true>(self, entries, payload, rest_tokens, dst)
            }
            (SymbolWidth::U12, true) => {
                decode_inline_tail::<true, false>(self, entries, payload, rest_tokens, dst)
            }
            (SymbolWidth::U12, false) => {
                decode_inline_tail::<false, false>(self, entries, payload, rest_tokens, dst)
            }
        };
        written_prefix + pos
    }
}

/// Shared 16B-padded + exact-tail loop for [`InlineSymEntry`] random-access and prefix decoders.
#[inline(always)]
fn decode_inline_tail<const ALL_INLINE: bool, const IS_U8: bool>(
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
    while ti < end && pos + 16 <= target.len() {
        let code = if IS_U8 {
            usize::from(payload[ti])
        } else {
            read_u12_token(payload, ti) & mask
        };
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
    while ti < end && pos < target.len() {
        let code = if IS_U8 {
            usize::from(payload[ti])
        } else {
            read_u12_token(payload, ti) & mask
        };
        let e = entries[code];
        if ALL_INLINE || e.is_inline() {
            let take = e.inline_len().min(target.len() - pos);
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
    pos + decode_inline_tail::<ALL_INLINE, true>(
        table,
        entries,
        compressed,
        ti..compressed.len(),
        &mut target[pos..],
    )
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
    pos + decode_inline_tail::<ALL_INLINE, false>(
        table,
        entries,
        payload,
        ti..end,
        &mut target[pos..],
    )
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;
    use crate::codecs::symbol::symbol_table_capacity;
    use crate::util::narrow;

    fn build_test_table(
        width: SymbolWidth,
        phrases: &[Vec<u8>],
        len_max: usize,
        lp_list: &[&[u8]],
    ) -> SymbolTable {
        let cap = symbol_table_capacity(width, phrases.len() + lp_list.len());
        let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
        for (i, p) in phrases.iter().enumerate() {
            lens_pad[i] = narrow(p.len());
            table16[i][..p.len()].copy_from_slice(p);
        }
        if lp_list.is_empty() {
            SymbolTable::new(
                width,
                lens_pad,
                table16,
                narrow(phrases.len()),
                narrow(len_max),
            )
        } else {
            let mut lp_offsets = vec![0u32];
            let mut lp_bytes = Vec::new();
            for &p in lp_list {
                lp_bytes.extend_from_slice(p);
                lp_offsets.push(narrow(lp_bytes.len()));
            }
            SymbolTable::new_with_long_prefixes(
                width,
                lens_pad,
                table16,
                narrow(phrases.len()),
                narrow(len_max),
                (lp_offsets, lp_bytes),
            )
        }
    }

    fn make_synthetic_phrases(count: usize, len_max: usize, stride: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|i| {
                let len = if count == 4096 && len_max == 16 {
                    16
                } else {
                    (i % len_max) + 1
                };
                (0..len)
                    .map(|j| b'a' + narrow::<u8, _>((i * stride + j * 3) % 26))
                    .collect()
            })
            .collect()
    }

    fn pack_test_codes(width: SymbolWidth, codes: &[usize]) -> Vec<u8> {
        match width {
            SymbolWidth::U8 => codes.iter().map(|&c| narrow::<u8, _>(c)).collect(),
            SymbolWidth::U12 => {
                let mut bytes = Vec::with_capacity(codes.len() * 3 / 2 + 2);
                let mut iter = codes.iter().copied();
                while let Some(c0) = iter.next() {
                    if let Some(c1) = iter.next() {
                        bytes.push(narrow::<u8, _>(c0 & 0xFF));
                        bytes.push(narrow::<u8, _>(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)));
                        bytes.push(narrow::<u8, _>(c1 >> 4));
                    } else {
                        bytes.push(narrow::<u8, _>(c0 & 0xFF));
                        bytes.push(narrow::<u8, _>((c0 >> 8) & 0x0F));
                    }
                }
                bytes
            }
        }
    }

    #[test]
    fn u8_single_and_random_access_decode_batched_and_tails() {
        let phrases = make_synthetic_phrases(32, 16, 7);
        let table = build_test_table(SymbolWidth::U8, &phrases, 16, &[]);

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
                    let _ = table.decode_stream(SimdEmitter(simd), &tokens, 0..count, &mut single);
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
        for (width, phrase_count) in [(SymbolWidth::U8, 40usize), (SymbolWidth::U12, 320usize)] {
            let phrases = make_synthetic_phrases(phrase_count, 16, 7);
            let table = build_test_table(width, &phrases, 16, &[]);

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
        let phrases = make_synthetic_phrases(body_count, 16, 7);
        let table = build_test_table(width, &phrases, 16, lp_list);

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

            // Also verify odd-start single-stream LP decoding (tests `peel_odd_start`).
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
            let phrases = make_synthetic_phrases(phrase_count, len_max, 11);
            let table = build_test_table(width, &phrases, len_max, &[]);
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
            let phrases = make_synthetic_phrases(body_count, 16, 5);
            let table = build_test_table(width, &phrases, 16, &[lp0]);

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
        let phrases = make_synthetic_phrases(1100, 16, 5);
        let table = build_test_table(SymbolWidth::U12, &phrases, 16, &[lp0]);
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
