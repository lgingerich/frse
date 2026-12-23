//! Fixed-size 16B-stride and branchless random-access decoders for `SymbolWidth::U8` and
//! continuous bit-packed `SymbolWidth::U12`.
//!
//! # Trust requirement
//!
//! The fast decoders take codes straight from the payload: `U12` paths mask each code with
//! `& (SYMBOLS_MAX - 1)` so LLVM can drop table bounds checks, and `U8` codes index the 256-entry
//! table directly. Every stream these decoders see is either encoder output or validated by
//! `FrsePage::open` (`SymbolTable::validate_tokens_u8` / `validate_tokens_u12`) / trusted via
//! `FrsePage::open_trusted`.

use std::ops::Range;

use fearless_simd::{Simd, dispatch, prelude::*, u8x16};

use super::{
    PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolTable, SymbolWidth, U12_BYTES_LEN, U12_META_LEN_SHIFT,
    U12_OFF_MASK, u12_byte_offset,
};
use crate::util::slop::{PreloadedPrefix, copy_simd_inline, simd_level};
use crate::util::u64_to_usize;

/// Mask applied to every phrase length before advancing an output offset. Lengths are `<= 16`, so
/// the mask is a no-op on valid tables while proving `3 * 31 + 16 <= 128` for zero-check 128B quads.
const PHRASE_LEN_BOUND_MASK: u8 = 31;
const _: () = assert!(PHRASE_LEN_MAX <= PHRASE_LEN_BOUND_MASK);

impl SymbolTable {
    /// Branchless single-row decoder for token range `tokens` into `target`, handling an optional
    /// token-0 `LongPrefix` (`code >= body_count`) when `self.has_long_prefixes()` is true.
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
            self.decode_prefix_long_token0_scalar(payload, tokens, target);
        written_prefix + self.decode_stream(payload, rest_tokens, &mut target[written_prefix..])
    }

    #[inline(always)]
    fn decode_prefix_long_token0<S: Simd>(
        &self,
        simd: S,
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
        copy_simd_inline(simd, &prefix[..take], &mut target[..take]);
        (take, tokens.start + 1..tokens.end)
    }

    #[inline(always)]
    fn decode_prefix_long_token0_scalar(
        &self,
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
        target[..take].copy_from_slice(&prefix[..take]);
        (take, tokens.start + 1..tokens.end)
    }

    /// Decode the first `target.len()` bytes of `tokens` directly into `target` (used by `Delta16`
    /// backward-skip random access).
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
            self.decode_prefix_long_token0_scalar(payload, tokens, target);
        let target_rest = &mut target[written_prefix..];
        if target_rest.is_empty() || rest_tokens.is_empty() {
            return written_prefix;
        }
        let body_written = match self.width {
            SymbolWidth::U8 => {
                decode_prefix_body(self.u8_codec(), payload, rest_tokens, target_rest)
            }
            SymbolWidth::U12 => {
                decode_prefix_body(self.u12_codec(), payload, rest_tokens, target_rest)
            }
        };
        written_prefix + body_written
    }

    /// Width-hoisted `decode_head16` reusing an already-decoded `first_tok` (`tokens.start`).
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
            decode_head16_with_codec(
                self.u12_codec(),
                payload,
                (first_tok, rest_tokens, want),
                buf,
            );
        }
    }

    /// Decode a contiguous span of body-only tokens (`code < body_count`) into `target`.
    #[inline(never)]
    pub(crate) fn decode_tokens(&self, payload: &[u8], tokens: Range<usize>, target: &mut [u8]) {
        let _ = self.decode_stream(payload, tokens, target);
    }

    /// Decode a contiguous span of tokens that may include self-delimiting token-0 `LongPrefix`
    /// codes (`code >= body_count`) into `target`.
    #[inline(never)]
    pub(crate) fn decode_tokens_long_prefix(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        if tokens.is_empty() || self.body_count == 0 {
            return;
        }
        dispatch!(simd_level(), simd => {
            match self.width {
                SymbolWidth::U8 => {
                    decode_lp_tail_stream(simd, self.u8_codec(), payload, tokens, target);
                }
                SymbolWidth::U12 => {
                    decode_lp_tail_stream(simd, self.u12_codec(), payload, tokens, target);
                }
            }
        });
    }

    /// Single-pass direct-to-output prefixed row decoder for `const_prefix`-framed rows.
    #[inline]
    pub(crate) fn decode_prefixed_direct(
        &self,
        (payload, cp): (&[u8], &[u8]),
        out: (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        dispatch!(simd_level(), simd => {
            if self.has_long_prefixes() {
                self.decode_prefixed_direct_lp::<_, true>(simd, (payload, cp), out, next_group);
            } else {
                self.decode_prefixed_direct_lp::<_, false>(simd, (payload, cp), out, next_group);
            }
        });
    }

    #[inline]
    fn decode_prefixed_direct_lp<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        out: (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        match (self.width, self.len_max <= 8) {
            (SymbolWidth::U8, true) => {
                decode_prefixed_direct_inner::<S, HAS_LP, U8CodecSpec, Store64>(
                    self,
                    simd,
                    Store64,
                    (payload, cp),
                    out,
                    next_group,
                );
            }
            (SymbolWidth::U8, false) => {
                decode_prefixed_direct_inner::<S, HAS_LP, U8CodecSpec, Store128<S>>(
                    self,
                    simd,
                    Store128(simd),
                    (payload, cp),
                    out,
                    next_group,
                );
            }
            (SymbolWidth::U12, true) => {
                decode_prefixed_direct_inner::<S, HAS_LP, U12CodecSpec, Store64>(
                    self,
                    simd,
                    Store64,
                    (payload, cp),
                    out,
                    next_group,
                );
            }
            (SymbolWidth::U12, false) => {
                decode_prefixed_direct_inner::<S, HAS_LP, U12CodecSpec, Store128<S>>(
                    self,
                    simd,
                    Store128(simd),
                    (payload, cp),
                    out,
                    next_group,
                );
            }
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

    #[inline]
    fn decode_stream(&self, payload: &[u8], tokens: Range<usize>, target: &mut [u8]) -> usize {
        if tokens.is_empty() || self.body_count == 0 {
            return 0;
        }
        match self.width {
            SymbolWidth::U8 => decode_stream_codec(self.u8_codec(), payload, tokens, target),
            SymbolWidth::U12 => decode_stream_codec(self.u12_codec(), payload, tokens, target),
        }
    }

    /// 4-quarter interleaved decoder for `U8` and `U12` body-only streams (hides U12 table
    /// latency across 4 independent output pointers on wide out-of-order cores).
    #[inline]
    pub(crate) fn decode_four_quarter(
        &self,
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
            SymbolWidth::U8 => decode_lanes_codec::<U8CodecSpec, 4>(self, payload, quarters),
            SymbolWidth::U12 => decode_lanes_codec::<U12CodecSpec, 4>(self, payload, quarters),
        }
    }

    /// 2-half interleaved zero-bounds-check decoder for `U8` and `U12` body-only streams.
    #[inline]
    pub(crate) fn decode_two_half(&self, payload: &[u8], halves: [(Range<usize>, &mut [u8]); 2]) {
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
            SymbolWidth::U8 => decode_lanes_codec::<U8CodecSpec, 2>(self, payload, halves),
            SymbolWidth::U12 => decode_lanes_codec::<U12CodecSpec, 2>(self, payload, halves),
        }
    }

    /// 2-half batched decoder for `U8` and `U12` streams carrying self-delimiting token-0
    /// `LongPrefix` codes (`code >= body_count`).
    #[inline]
    pub(crate) fn decode_two_half_long_prefix(
        &self,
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
        dispatch!(simd_level(), simd => {
            match self.width {
                SymbolWidth::U8 => decode_two_half_lp_codec::<_, U8CodecSpec>(self, simd, payload, halves),
                SymbolWidth::U12 => decode_two_half_lp_codec::<_, U12CodecSpec>(self, simd, payload, halves),
            }
        });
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
    fn u12_codec(&self) -> U12Codec<'_> {
        let (meta, dict_bytes) = self.tables_u12();
        U12Codec {
            sym: self,
            meta,
            dict_bytes,
        }
    }
}

/// Fixed-width phrase copy strategy: 8B GPR copies (`Store64`, when `len_max <= 8`), 16B scalar
/// copies (`Store16`), or 16B SIMD vector copies (`Store128<S>` — keeps data in vector registers
/// instead of integer GPRs during GPR-heavy loops).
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
struct Store16;

impl CopyStore for Store16 {
    const WIDTH: usize = 16;

    #[inline(always)]
    fn copy_fixed(self, src: &[u8], dst: &mut [u8]) {
        dst[..16].copy_from_slice(&src[..16]);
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

trait SymCodec<'a>: Copy {
    type Entry: Copy;
    type QuadRef<'b>: Copy;

    const QUAD_LOAD_BYTES: usize;
    const QUAD_STEP_BYTES: usize;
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
    fn emit_16(self, code: usize, dst: &mut [u8]) -> usize;
    fn emit_16_or_exact(self, code: usize, dst: &mut [u8], pos: usize) -> usize;
    fn phrase_exact(self, code: usize) -> &'a [u8];
    fn peel_odd_start(self, payload: &[u8], tokens: &mut Range<usize>, out: &mut &mut [u8]);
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
        payload.get(token_index..)?.first_chunk::<4>()
    }

    #[inline(always)]
    fn load_even_quad_at(self, slice: &[u8], byte_off: usize) -> Option<&[u8; 4]> {
        slice.get(byte_off..)?.first_chunk::<4>()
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
    fn emit_16(self, code: usize, dst: &mut [u8]) -> usize {
        let c = code & 0xFF;
        dst[..16].copy_from_slice(&self.table[c]);
        usize::from(self.lens[c])
    }

    #[inline(always)]
    fn emit_16_or_exact(self, code: usize, dst: &mut [u8], pos: usize) -> usize {
        let len = usize::from(self.lens[code]);
        if let Some(chunk) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<16>()) {
            chunk.copy_from_slice(&self.table[code]);
        } else {
            dst[pos..pos + len].copy_from_slice(&self.table[code][..len]);
        }
        len
    }

    #[inline(always)]
    fn phrase_exact(self, code: usize) -> &'a [u8] {
        &self.table[code][..usize::from(self.lens[code])]
    }

    #[inline(always)]
    fn peel_odd_start(self, _payload: &[u8], _tokens: &mut Range<usize>, _out: &mut &mut [u8]) {}

    #[inline(always)]
    fn assert_even_tail(self, _tail: &Range<usize>) {}
}

#[derive(Clone, Copy)]
struct U12Codec<'a> {
    sym: &'a SymbolTable,
    meta: &'a [u32; SYMBOLS_MAX],
    dict_bytes: &'a [u8; U12_BYTES_LEN],
}

impl<'a> SymCodec<'a> for U12Codec<'a> {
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
        read_u12_token(payload, token_index) & (SYMBOLS_MAX - 1)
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
        payload
            .get(u12_byte_offset(token_index)..)?
            .first_chunk::<8>()
    }

    #[inline(always)]
    fn load_even_quad_at(self, slice: &[u8], byte_off: usize) -> Option<&[u8; 8]> {
        slice.get(byte_off..)?.first_chunk::<8>()
    }

    #[inline(always)]
    fn unpack_quad(self, chunk: &[u8; 8], token_index: usize) -> [usize; 4] {
        unpack_u12_quad(*chunk, (token_index & 1) * 4)
    }

    #[inline(always)]
    fn unpack_quad_shifted(self, chunk: &[u8; 8], bit_shift: usize) -> [usize; 4] {
        unpack_u12_quad(*chunk, bit_shift)
    }

    #[inline(always)]
    fn unpack_even_quad(self, chunk: &[u8; 8]) -> [usize; 4] {
        unpack_u12_quad(*chunk, 0)
    }

    #[inline(always)]
    fn load_entry(self, code: usize) -> u32 {
        self.meta[code]
    }

    #[inline(always)]
    fn store_entry<W: CopyStore>(self, store: W, m: u32, dst: &mut [u8]) {
        let off = (m as usize) & U12_OFF_MASK;
        store.copy_fixed(&self.dict_bytes[off..off + W::WIDTH], dst);
    }

    #[inline(always)]
    fn entry_len_bounded(self, m: u32) -> usize {
        (m >> U12_META_LEN_SHIFT) as usize
    }

    #[inline(always)]
    fn emit_16(self, code: usize, dst: &mut [u8]) -> usize {
        let m = self.meta[code & (SYMBOLS_MAX - 1)];
        let off = (m as usize) & U12_OFF_MASK;
        dst[..16].copy_from_slice(&self.dict_bytes[off..off + 16]);
        (m >> U12_META_LEN_SHIFT) as usize
    }

    #[inline(always)]
    fn emit_16_or_exact(self, code: usize, dst: &mut [u8], pos: usize) -> usize {
        let m = self.meta[code];
        let off = (m as usize) & U12_OFF_MASK;
        let len = (m >> U12_META_LEN_SHIFT) as usize;
        if let Some(chunk) = dst.get_mut(pos..).and_then(|s| s.first_chunk_mut::<16>()) {
            chunk.copy_from_slice(&self.dict_bytes[off..off + 16]);
        } else {
            dst[pos..pos + len].copy_from_slice(&self.dict_bytes[off..off + len]);
        }
        len
    }

    #[inline(always)]
    fn phrase_exact(self, code: usize) -> &'a [u8] {
        let m = self.meta[code];
        let off = (m as usize) & U12_OFF_MASK;
        let len = (m >> U12_META_LEN_SHIFT) as usize;
        &self.dict_bytes[off..off + len]
    }

    #[inline(always)]
    fn peel_odd_start(self, payload: &[u8], tokens: &mut Range<usize>, out: &mut &mut [u8]) {
        if tokens.start >= tokens.end || (tokens.start & 1) == 0 {
            return;
        }
        let code = self.read_token(payload, tokens.start);
        let len = self.emit_16_or_exact(code, out, 0);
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

struct U12CodecSpec;
impl SymCodecSpec for U12CodecSpec {
    type Codec<'a> = U12Codec<'a>;

    #[inline(always)]
    fn bind(sym: &SymbolTable) -> U12Codec<'_> {
        sym.u12_codec()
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
                            simd,
                            payload,
                            toks,
                            &mut output[body_start..row_end],
                        )
                    } else {
                        (0, toks)
                    };
                    if !rest_tokens.is_empty() {
                        // Bind inside the per-row loop so `(meta, dict_bytes)` stay in registers
                        // across the quad loop instead of spilling across `next_group`.
                        let _ = decode_stream_store(
                            Spec::bind(sym),
                            store,
                            payload,
                            rest_tokens,
                            &mut output[body_start + lp_written..],
                        );
                    }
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
        codec.emit_16(first_tok, buf)
    };
    if pos >= want || rest_tokens.is_empty() {
        return;
    }
    for ti in rest_tokens {
        let code = codec.read_token(payload, ti);
        pos += codec.emit_16(code, &mut buf[pos..]);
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
        position += codec.emit_16(code, &mut target[position..]);
        token_index += 1;
    }
    while token_index < token_end && position < target.len() {
        let phrase = codec.phrase_exact(codec.read_token(payload, token_index));
        let take = phrase.len().min(target.len() - position);
        target[position..position + take].copy_from_slice(&phrase[..take]);
        position += take;
        token_index += 1;
    }
    position
}

/// Emit 4 phrases into a proven 128B output window (straight-line so LLVM proves `p <= 93`).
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

/// Emit 4 phrases per lane across two disjoint 128B windows for 2-way ILP with 0 register spills.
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

#[inline(always)]
fn decode_stream_codec<'a, C: SymCodec<'a>>(
    codec: C,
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
        decode_stream_store(codec, Store16, payload, tokens, target)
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
        let e = codec.load_entry(codec.read_token(payload, token_index));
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

macro_rules! step_pair_quad {
    ($codec:expr, $store:expr, $s0:expr, $s1:expr, $in_off:expr, $o0:ident, $o1:ident) => {
        if let (Some(ch0), Some(ch1), Some(w0), Some(w1)) = (
            $codec.load_even_quad_at($s0, $in_off),
            $codec.load_even_quad_at($s1, $in_off),
            $o0.first_chunk_mut::<128>(),
            $o1.first_chunk_mut::<128>(),
        ) {
            let (a0, a1) = emit_quad_interleaved2(
                $codec,
                $store,
                ($codec.unpack_even_quad(ch0), $codec.unpack_even_quad(ch1)),
                (w0, w1),
            );
            $o0 = &mut $o0[a0..];
            $o1 = &mut $o1[a1..];
        }
    };
}

#[inline(never)]
fn decode_lanes_codec<Spec: SymCodecSpec, const N: usize>(
    sym: &SymbolTable,
    payload: &[u8],
    mut lanes: [(Range<usize>, &mut [u8]); N],
) {
    let codec = Spec::bind(sym);
    for (tokens, out) in &mut lanes {
        codec.peel_odd_start(payload, tokens, out);
    }
    let mut max_quads = usize::MAX;
    let mut byte_starts = [0usize; N];
    for (i, (tokens, _)) in lanes.iter().enumerate() {
        max_quads = max_quads.min(codec.avail_quads(payload.len(), tokens.start, tokens.end));
        byte_starts[i] = codec.token_byte_offset(tokens.start);
    }
    let (decoded_tokens, offs) = {
        let outs: [&mut [u8]; N] = lanes.each_mut().map(|(_, o)| &mut **o);
        if codec.sym().len_max <= 8 {
            decode_lanes_body_quads(codec, Store64, payload, (byte_starts, max_quads), outs)
        } else {
            decode_lanes_body_quads(codec, Store16, payload, (byte_starts, max_quads), outs)
        }
    };
    for ((tokens, out), off) in lanes.into_iter().zip(offs) {
        let tail = tokens.start + decoded_tokens..tokens.end;
        codec.assert_even_tail(&tail);
        let _ = decode_stream_codec(codec, payload, tail, &mut out[off..]);
    }
}

#[inline(always)]
fn decode_lanes_body_quads<'a, C: SymCodec<'a>, W: CopyStore, const N: usize>(
    codec: C,
    store: W,
    payload: &[u8],
    (byte_starts, max_quads): ([usize; N], usize),
    outs: [&mut [u8]; N],
) -> (usize, [usize; N]) {
    if max_quads == 0 {
        return (0, [0; N]);
    }
    let stream_len = max_quads * C::QUAD_STEP_BYTES + C::QUAD_OVERREAD;
    let streams: [&[u8]; N] = byte_starts.map(|s| &payload[s..s + stream_len]);
    let orig_lens: [usize; N] = std::array::from_fn(|i| outs[i].len());
    let mut in_off = 0usize;
    let mut rem_lens = [0usize; N];

    let mut it = outs.into_iter();
    match N {
        2 => {
            let (mut o0, mut o1) = (
                it.next().expect("N=2 lane 0"),
                it.next().expect("N=2 lane 1"),
            );
            let (s0, s1) = (streams[0], streams[1]);
            while in_off + C::QUAD_LOAD_BYTES <= stream_len {
                if o0.len().min(o1.len()) < 128 {
                    break;
                }
                step_pair_quad!(codec, store, s0, s1, in_off, o0, o1);
                in_off += C::QUAD_STEP_BYTES;
            }
            rem_lens[0] = o0.len();
            rem_lens[1] = o1.len();
        }
        4 => {
            let (mut o0, mut o1, mut o2, mut o3) = (
                it.next().expect("N=4 lane 0"),
                it.next().expect("N=4 lane 1"),
                it.next().expect("N=4 lane 2"),
                it.next().expect("N=4 lane 3"),
            );
            let (s0, s1, s2, s3) = (streams[0], streams[1], streams[2], streams[3]);
            while in_off + C::QUAD_LOAD_BYTES <= stream_len {
                if o0.len().min(o1.len()).min(o2.len()).min(o3.len()) < 128 {
                    break;
                }
                step_pair_quad!(codec, store, s0, s1, in_off, o0, o1);
                step_pair_quad!(codec, store, s2, s3, in_off, o2, o3);
                in_off += C::QUAD_STEP_BYTES;
            }
            rem_lens[0] = o0.len();
            rem_lens[1] = o1.len();
            rem_lens[2] = o2.len();
            rem_lens[3] = o3.len();
        }
        _ => unreachable!("decode_lanes_body_quads only supports N = 2 or N = 4"),
    }
    (
        (in_off / C::QUAD_STEP_BYTES) * 4,
        std::array::from_fn(|i| orig_lens[i] - rem_lens[i]),
    )
}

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
            let store = Store128(simd);
            let body_count = usize::from(sym.body_count);
            let orig_lens = [out0.len(), out1.len()];
            let (mut o0, mut o1) = (&mut *out0, &mut *out1);
            let (mut tok0, mut tok1) = (tokens0.start, tokens1.start);

            while tok0 + 4 <= tokens0.end
                && tok1 + 4 <= tokens1.end
                && o0.len().min(o1.len()) >= 128
            {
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
                        (o0.first_chunk_mut::<128>(), o1.first_chunk_mut::<128>())
                {
                    let (a0, a1) = emit_quad_interleaved2(codec, store, (c0, c1), (w0, w1));
                    o0 = &mut o0[a0..];
                    o1 = &mut o1[a1..];
                    tok0 += 4;
                    tok1 += 4;
                } else {
                    tok0 += emit_lp_half(simd, codec, c0, clean0, &mut o0);
                    tok1 += emit_lp_half(simd, codec, c1, clean1, &mut o1);
                }
            }
            let (off0, off1) = (orig_lens[0] - o0.len(), orig_lens[1] - o1.len());
            decode_lp_tail_stream(simd, codec, payload, tok0..tokens0.end, &mut out0[off0..]);
            decode_lp_tail_stream(simd, codec, payload, tok1..tokens1.end, &mut out1[off1..]);
        },
    );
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
        *pos = p + codec.emit_16_or_exact(code, out, p);
    } else {
        let prefix = codec.sym().long_prefix(code - body_count);
        copy_simd_inline(simd, prefix, &mut out[p..p + prefix.len()]);
        *pos = p + prefix.len();
    }
}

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
    let store = Store128(simd);
    let body_count = usize::from(codec.sym().body_count);
    let mut tok = tokens.start;
    while tok + 4 <= tokens.end {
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
    for tok_idx in tok..tokens.end {
        emit_lp_or_body(
            simd,
            codec,
            codec.read_token(payload, tok_idx),
            target,
            &mut written,
        );
    }
}

#[inline(always)]
fn unpack_u8_quad(chunk: [u8; 4]) -> [usize; 4] {
    [
        usize::from(chunk[0]),
        usize::from(chunk[1]),
        usize::from(chunk[2]),
        usize::from(chunk[3]),
    ]
}

#[inline(always)]
fn unpack_u12_quad(chunk: [u8; 8], bit_shift: usize) -> [usize; 4] {
    const MASK: u64 = (SYMBOLS_MAX - 1) as u64;
    let word = u64::from_le_bytes(chunk) >> bit_shift;
    [
        u64_to_usize(word & MASK),
        u64_to_usize((word >> 12) & MASK),
        u64_to_usize((word >> 24) & MASK),
        u64_to_usize((word >> 36) & MASK),
    ]
}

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
    (byte0 | ((byte1 & 0x0F) << 8), (byte1 >> 4) | (byte2 << 4))
}

#[cfg(test)]
mod tests {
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
                let _ = table.decode_stream(&tokens, 0..count, &mut single);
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
                0 => 0,
                1 => 1,
                2 => 3,
                3 => 18,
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
            fx.table
                .decode_tokens_long_prefix(&fx.payload, 0..tok_count, &mut single_out);
            assert_eq!(single_out, fx.expected);

            for start_row in [1usize, 2, 3] {
                let ts = fx.row_tok_ends[start_row] as usize;
                let bs = fx.row_byte_ends[start_row] as usize;
                let mut slice_out = vec![0xA5u8; fx.expected.len() - bs];
                fx.table
                    .decode_tokens_long_prefix(&fx.payload, ts..tok_count, &mut slice_out);
                assert_eq!(slice_out, &fx.expected[bs..]);
            }

            for shift in [0usize, 1, 2, 3] {
                let mid = 80 + shift;
                let mut h_out = vec![0x5Au8; fx.expected.len()];
                let om = fx.row_byte_ends[mid] as usize;
                let tm = fx.row_tok_ends[mid] as usize;
                let (out0, out1) = h_out.split_at_mut(om);
                fx.table.decode_two_half_long_prefix(
                    &fx.payload,
                    [(0..tm, out0), (tm..tok_count, out1)],
                );
                assert_eq!(h_out, fx.expected, "width={width:?} shift={shift}");
            }
        }
    }

    #[test]
    fn copy_simd_inline_covers_all_length_boundaries() {
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 272] {
            let src: Vec<u8> = (0..len).map(|i| narrow((i * 37 + 13) & 0xFF)).collect();
            let mut dst = vec![0xA5u8; len + 8];
            dispatch!(simd_level(), simd => {
                copy_simd_inline(simd, &src, &mut dst[..len]);
            });
            assert_eq!(&dst[..len], src.as_slice(), "len={len}");
            assert!(dst[len..].iter().all(|&b| b == 0xA5));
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
        let halves = [(t0..t1, s0), (t1..t2, s1)];
        if has_lp {
            table.decode_two_half_long_prefix(payload, halves);
        } else {
            table.decode_two_half(payload, halves);
        }
        assert_eq!(out, slice_expected, "splits={splits:?} has_lp={has_lp}");
    }

    #[test]
    fn two_half_odd_start_peel_all_parities_and_compact_tables() {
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
            let mut single = vec![0xA5u8; expected.len()];
            table.decode_tokens(&payload, 0..codes.len(), &mut single);
            assert_eq!(single, expected);

            for parity_mask in 0..4usize {
                let splits = [parity_mask & 1, 128 + ((parity_mask >> 1) & 1), codes.len()];
                assert_two_half_slice(&table, &payload, &byte_offs, &expected, splits, false);
            }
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
    fn u12_reload_from_wire_width_transitions() {
        use crate::util::wire::WireReader;

        let lp0: &[u8] = b"https://cdn.example.com/assets/v2/";
        let phrases = make_synthetic_phrases(1100, 16, 5);
        let table = build_test_table(SymbolWidth::U12, &phrases, 16, &[lp0]);
        let mut wire_u12_4k = Vec::new();
        table.write_wire(&mut wire_u12_4k);
        let mut reused = SymbolTable::empty();
        reused
            .reload_from_wire(&mut WireReader::new(&wire_u12_4k))
            .expect("reload U12");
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
            .expect("reload small U12");
        assert_eq!(
            (reused.table_capacity(), reused.phrase(0)),
            (SYMBOLS_MAX, &b"hi"[..])
        );
        reused
            .reload_from_wire(&mut WireReader::new(&[0, 0]))
            .expect("reload empty");
        assert_eq!(reused.table_capacity(), 0);
        reused
            .reload_from_wire(&mut WireReader::new(&wire_u12_4k))
            .expect("reload U12 again");
        assert_eq!(reused, table);
    }
}
