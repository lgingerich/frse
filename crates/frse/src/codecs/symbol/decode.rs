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

use super::{PHRASE_LEN_MAX, SymbolTable, SymbolWidth, u12_byte_offset};
use crate::config::RESIDUAL_PADDING_BYTES;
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

/// Inline 16-byte SIMD copy for `LongPrefix` entries (`17..=272 B`), avoiding libc `memmove`
/// call/stub overhead on every row in hot `Direct + Symbol` decode loops.
#[inline(always)]
fn copy_long_prefix_simd<S: Simd>(simd: S, src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    if len < 16 {
        dst[..len].copy_from_slice(src);
        return;
    }
    let mut off = 0usize;
    while off + 16 < len {
        u8x16::from_slice(simd, &src[off..off + 16]).store_slice(&mut dst[off..off + 16]);
        off += 16;
    }
    let tail = len - 16;
    u8x16::from_slice(simd, &src[tail..len]).store_slice(&mut dst[tail..len]);
}

#[inline(always)]
fn make_cp_vec<S: Simd>(simd: S, cp: &[u8]) -> Option<u8x16<S>> {
    (1..=16).contains(&cp.len()).then(|| {
        let mut pad = [0u8; 16];
        pad[..cp.len()].copy_from_slice(cp);
        u8x16::from_slice(simd, &pad)
    })
}

#[inline(always)]
fn write_const_prefix<S: Simd>(cp: &[u8], cp_vec: Option<u8x16<S>>, dst: &mut [u8], pos: usize) {
    if let Some(vec) = cp_vec
        && pos + 16 <= dst.len()
    {
        vec.store_slice(&mut dst[pos..pos + 16]);
    } else if !cp.is_empty() {
        dst[pos..pos + cp.len()].copy_from_slice(cp);
    }
}

#[inline(always)]
fn emit_u12_quad_rows_4q<S: Simd, const N: usize>(
    simd: S,
    (table, lens): (&[[u8; 16]; N], &[u8; N]),
    payload: &[u8],
    (pos, t_start, mut rem_quads): (&mut [usize; 4], &mut [usize; 4], usize),
    [out0, out1, out2, out3]: &mut [&mut [u8]; 4],
) {
    let shifts = [
        (t_start[0] & 1) * 4,
        (t_start[1] & 1) * 4,
        (t_start[2] & 1) * 4,
        (t_start[3] & 1) * 4,
    ];
    let mut boff = [
        u12_byte_offset(t_start[0]),
        u12_byte_offset(t_start[1]),
        u12_byte_offset(t_start[2]),
        u12_byte_offset(t_start[3]),
    ];
    while rem_quads > 0
        && let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
            payload.get(boff[0]..).and_then(|s| s.first_chunk::<8>()),
            payload.get(boff[1]..).and_then(|s| s.first_chunk::<8>()),
            payload.get(boff[2]..).and_then(|s| s.first_chunk::<8>()),
            payload.get(boff[3]..).and_then(|s| s.first_chunk::<8>()),
        )
        && let Some(wins) =
            four_quarter_windows([&mut *out0, &mut *out1, &mut *out2, &mut *out3], *pos)
    {
        let quads = [
            unpack_u12_quad::<N>(*c0, shifts[0]),
            unpack_u12_quad::<N>(*c1, shifts[1]),
            unpack_u12_quad::<N>(*c2, shifts[2]),
            unpack_u12_quad::<N>(*c3, shifts[3]),
        ];
        let [w0, w1, w2, w3] =
            emit_four_tokens_four_quarter_128_simd(simd, quads, table, lens, wins);
        pos[0] += w0;
        pos[1] += w1;
        pos[2] += w2;
        pos[3] += w3;
        boff[0] += 6;
        boff[1] += 6;
        boff[2] += 6;
        boff[3] += 6;
        t_start[0] += 4;
        t_start[1] += 4;
        t_start[2] += 4;
        t_start[3] += 4;
        rem_quads -= 1;
    }
}

impl SymbolTable {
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
        if tokens.is_empty() || self.body_count == 0 {
            return 0;
        }
        let (written_prefix, rest_tokens) =
            self.decode_prefix_long_token0(ScalarEmitter, payload, tokens, target);
        let decoded_len = written_prefix
            + self.decode_stream::<EXACT, _>(
                ScalarEmitter,
                payload,
                rest_tokens,
                &mut target[written_prefix..],
            );
        if !EXACT {
            assert!(
                decoded_len + usize::from(PHRASE_LEN_MAX) <= target.len(),
                "callers size target for the row plus one 16-byte phrase store"
            );
        }
        decoded_len
    }

    /// Emit optional token-0 `LongPrefix` into `target` (clamped to `target.len()`), returning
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
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                let (table, lens) = self.tables_array::<N>();
                decode_prefix_u12_body::<N>(payload, rest_tokens, table, lens, target_rest)
            }),
        };
        written_prefix + body_written
    }

    /// Width-hoisted `decode_head16` variant that reuses an already-decoded `first_tok` (`tokens.start`),
    /// avoiding per-row `SymbolWidth` and `U12`-tier dispatch in `Direct + Symbol` `IN`-list scans.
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
        let mut pos = if self.has_long_prefixes() && first_tok >= usize::from(self.body_count) {
            let phrase = self.long_prefix(first_tok - usize::from(self.body_count));
            let take = phrase.len().min(want);
            buf[..take].copy_from_slice(&phrase[..take]);
            take
        } else {
            buf[..16].copy_from_slice(&self.table16[first_tok]);
            usize::from(self.lens_pad[first_tok])
        };
        if pos >= want || rest_tokens.is_empty() {
            return;
        }
        if IS_U8 {
            let (table, lens) = self.tables_u8();
            for &b in &payload[rest_tokens] {
                let code = usize::from(b);
                buf[pos..pos + 16].copy_from_slice(&table[code]);
                pos += usize::from(lens[code]);
                if pos >= want {
                    break;
                }
            }
        } else {
            let mut ti = rest_tokens.start;
            while ti < rest_tokens.end {
                let code = read_u12_token(payload, ti);
                buf[pos..pos + 16].copy_from_slice(&self.table16[code]);
                pos += usize::from(self.lens_pad[code]);
                ti += 1;
                if pos >= want {
                    break;
                }
            }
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
fn decode_prefix_u12_body<const N: usize>(
    payload: &[u8],
    tokens: Range<usize>,
    table: &[[u8; 16]; N],
    lens: &[u8; N],
    target: &mut [u8],
) -> usize {
    let mask = N - 1;
    let mut token_index = tokens.start;
    let token_end = tokens.end;
    let mut position = 0usize;
    while token_index < token_end && position + 16 <= target.len() {
        let code = read_u12_token(payload, token_index) & mask;
        target[position..position + 16].copy_from_slice(&table[code]);
        position += usize::from(lens[code]);
        token_index += 1;
    }
    while token_index < token_end && position < target.len() {
        let code = read_u12_token(payload, token_index) & mask;
        let len = usize::from(lens[code]);
        let take = len.min(target.len() - position);
        target[position..position + take].copy_from_slice(&table[code][..take]);
        position += take;
        token_index += 1;
    }
    position
}

impl SymbolTable {
    /// Decode a contiguous span of body-only tokens (`code < body_count`) from `payload` into
    /// `target` using 128B batched SIMD windows, falling back to 16B stores and then exact copies
    /// near the end.
    #[inline(always)]
    pub(crate) fn decode_tokens_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        let _ = self.decode_stream::<true, _>(SimdEmitter(simd), payload, tokens, target);
    }

    /// Decode a contiguous span of tokens that may include self-delimiting token-0 `LongPrefix`
    /// codes (`code >= body_count`) from `payload` into `target` using SIMD 16B/128B fast paths
    /// without consulting per-row token counts.
    #[inline(always)]
    pub(crate) fn decode_tokens_long_prefix_simd<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        tokens: Range<usize>,
        target: &mut [u8],
    ) {
        if tokens.is_empty() || self.body_count == 0 {
            return;
        }
        match self.width {
            SymbolWidth::U8 => {
                let (table, lens) = self.tables_u8();
                decode_lp_tail_stream::<S, 256, 4, 4>(
                    simd,
                    LpTables {
                        sym: self,
                        table,
                        lens,
                    },
                    payload,
                    tokens,
                    target,
                    unpack_u8_quad,
                );
            }
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                let (table, lens) = self.tables_array::<N>();
                let bit_shift = (tokens.start & 1) * 4;
                decode_lp_tail_stream::<S, N, 8, 6>(
                    simd,
                    LpTables {
                        sym: self,
                        table,
                        lens,
                    },
                    payload,
                    tokens,
                    target,
                    |chunk| unpack_u12_quad::<N>(chunk, bit_shift),
                );
            }),
        }
    }

    /// Decode one row's token range `tokens` from `payload` into `target` using SIMD, handling an
    /// optional token-0 `LongPrefix` when `self.has_long_prefixes()` is true.
    #[inline(always)]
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
        let _ = self.decode_stream::<true, _>(
            emitter,
            payload,
            rest_tokens,
            &mut target[written_prefix..],
        );
    }

    /// Decode `const_prefix`-framed rows directly into `output` (zero intermediate scratch buffer
    /// or second-pass scatter) with `SymbolWidth`, `U12` tier `N`, and `has_long_prefixes` hoisted
    /// once across the entire range.
    ///
    /// `next_group` populates `tok_offs[0..=count]` with token boundaries for the next chunk of
    /// rows (`<= 64`) and returns `count` (`0` when exhausted).
    #[inline(always)]
    pub(crate) fn decode_prefixed_rows_simd<S: Simd>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        (output, row_offsets): (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        if self.has_long_prefixes() {
            self.decode_prefixed_rows_dispatch::<S, true>(
                simd,
                (payload, cp),
                (output, row_offsets),
                next_group,
            );
        } else {
            self.decode_prefixed_rows_dispatch::<S, false>(
                simd,
                (payload, cp),
                (output, row_offsets),
                next_group,
            );
        }
    }

    #[inline(always)]
    fn decode_prefixed_rows_dispatch<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        out: (&mut [u8], &[u32]),
        next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        match self.width {
            SymbolWidth::U8 => {
                self.decode_prefixed_rows_u8::<S, HAS_LP>(simd, (payload, cp), out, next_group);
            }
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                self.decode_prefixed_rows_u12_tier::<S, N, HAS_LP>(
                    simd,
                    (payload, cp),
                    out,
                    next_group,
                );
            }),
        }
    }

    #[inline(never)]
    fn decode_prefixed_rows_u8<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        (output, row_offsets): (&mut [u8], &[u32]),
        mut next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        let emitter = SimdEmitter(simd);
        let cp_vec = make_cp_vec(simd, cp);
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
                write_const_prefix(cp, cp_vec, output, row_start);
                let body_start = row_start + cp.len();
                if row_end <= body_start || self.body_count == 0 {
                    continue;
                }
                let toks = tok_offs[idx]..tok_offs[idx + 1];
                if toks.is_empty() {
                    continue;
                }
                let (lp_written, rest) = if HAS_LP {
                    self.decode_prefix_long_token0(
                        emitter,
                        payload,
                        toks,
                        &mut output[body_start..row_end],
                    )
                } else {
                    (0, toks)
                };
                if rest.is_empty() {
                    continue;
                }
                let rest_start = body_start + lp_written;
                if row_end + 16 <= output.len() {
                    let _ = self.decode_u8_stream::<false, _>(
                        emitter,
                        &payload[rest],
                        &mut output[rest_start..],
                    );
                } else {
                    let _ = self.decode_u8_stream::<true, _>(
                        emitter,
                        &payload[rest],
                        &mut output[rest_start..row_end],
                    );
                }
            }
        }
    }

    #[inline(never)]
    fn decode_prefixed_rows_u12_tier<S: Simd, const N: usize, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp): (&[u8], &[u8]),
        (output, row_offsets): (&mut [u8], &[u32]),
        mut next_group: impl FnMut(&mut [usize; 65]) -> usize,
    ) {
        let (table, lens) = self.tables_array::<N>();
        let cp_vec = make_cp_vec(simd, cp);
        let mut tok_offs = [0usize; 65];
        let mut out_idx = 0usize;

        while let count = next_group(&mut tok_offs)
            && count > 0
        {
            if count >= 4 && self.body_count > 0 {
                let q = count / 4;
                let base_off = row_offsets[out_idx] as usize;
                let b1 = row_offsets[out_idx + q] as usize - base_off;
                let b2 = row_offsets[out_idx + q * 2] as usize - base_off;
                let b3 = row_offsets[out_idx + q * 3] as usize - base_off;
                let b4 = row_offsets[out_idx + q * 4] as usize - base_off;
                let (out0, rest) = output[base_off..base_off + b4].split_at_mut(b1);
                let (out1, rest) = rest.split_at_mut(b2 - b1);
                let (out2, out3) = rest.split_at_mut(b3 - b2);
                let bases = [base_off, base_off + b1, base_off + b2, base_off + b3];
                let mut outs = [out0, out1, out2, out3];

                for step in 0..q {
                    let rows = [step, q + step, q * 2 + step, q * 3 + step];
                    self.decode_prefixed_u12_quad_rows::<S, N, HAS_LP>(
                        simd,
                        (table, lens),
                        (payload, cp, cp_vec),
                        (
                            &row_offsets[out_idx..=out_idx + count],
                            &tok_offs[..=count],
                            rows,
                            bases,
                        ),
                        &mut outs,
                    );
                }
                for idx in q * 4..count {
                    self.decode_prefixed_u12_single_row::<S, N, HAS_LP>(
                        simd,
                        (payload, cp, cp_vec),
                        tok_offs[idx]..tok_offs[idx + 1],
                        output,
                        row_offsets[out_idx + idx] as usize
                            ..row_offsets[out_idx + idx + 1] as usize,
                    );
                }
            } else {
                for idx in 0..count {
                    self.decode_prefixed_u12_single_row::<S, N, HAS_LP>(
                        simd,
                        (payload, cp, cp_vec),
                        tok_offs[idx]..tok_offs[idx + 1],
                        output,
                        row_offsets[out_idx + idx] as usize
                            ..row_offsets[out_idx + idx + 1] as usize,
                    );
                }
            }
            out_idx += count;
        }
    }

    #[inline(always)]
    fn decode_prefixed_u12_quad_rows<S: Simd, const N: usize, const HAS_LP: bool>(
        &self,
        simd: S,
        tables: (&[[u8; 16]; N], &[u8; N]),
        (payload, cp, cp_vec): (&[u8], &[u8], Option<u8x16<S>>),
        (row_offsets, tok_offs, rows, bases): (&[u32], &[usize], [usize; 4], [usize; 4]),
        outs: &mut [&mut [u8]; 4],
    ) {
        let mut pos = [0usize; 4];
        let mut row_ends = [0usize; 4];
        let mut t_start = [0usize; 4];
        let mut t_end = [0usize; 4];
        let cp_len = cp.len();

        for k in 0..4 {
            let r = rows[k];
            let r_start = row_offsets[r] as usize - bases[k];
            let r_end = row_offsets[r + 1] as usize - bases[k];
            row_ends[k] = r_end;
            if r_end <= r_start {
                continue;
            }
            write_const_prefix(cp, cp_vec, outs[k], r_start);
            let body_start = r_start + cp_len;
            if r_end <= body_start {
                continue;
            }
            let toks = tok_offs[r]..tok_offs[r + 1];
            if toks.is_empty() {
                continue;
            }
            let (lp_written, rest) = if HAS_LP {
                self.decode_prefix_long_token0(
                    SimdEmitter(simd),
                    payload,
                    toks,
                    &mut outs[k][body_start..r_end],
                )
            } else {
                (0, toks)
            };
            pos[k] = body_start + lp_written;
            t_start[k] = rest.start;
            t_end[k] = rest.end;
        }

        let min_toks = (t_end[0] - t_start[0])
            .min(t_end[1] - t_start[1])
            .min(t_end[2] - t_start[2])
            .min(t_end[3] - t_start[3]);
        if min_toks >= 4 {
            emit_u12_quad_rows_4q::<S, N>(
                simd,
                tables,
                payload,
                (&mut pos, &mut t_start, min_toks / 4),
                outs,
            );
        }

        let emitter = SimdEmitter(simd);
        for k in 0..4 {
            if t_start[k] < t_end[k] {
                let dst = &mut outs[k];
                if row_ends[k] + 16 <= dst.len() {
                    let _ = self.decode_u12_stream_tier::<N, false, _>(
                        emitter,
                        payload,
                        t_start[k]..t_end[k],
                        &mut dst[pos[k]..],
                    );
                } else {
                    let _ = self.decode_u12_stream_tier::<N, true, _>(
                        emitter,
                        payload,
                        t_start[k]..t_end[k],
                        &mut dst[pos[k]..row_ends[k]],
                    );
                }
            }
        }
    }

    #[inline(always)]
    fn decode_prefixed_u12_single_row<S: Simd, const N: usize, const HAS_LP: bool>(
        &self,
        simd: S,
        (payload, cp, cp_vec): (&[u8], &[u8], Option<u8x16<S>>),
        toks: Range<usize>,
        output: &mut [u8],
        row_bytes: Range<usize>,
    ) {
        if row_bytes.is_empty() {
            return;
        }
        write_const_prefix(cp, cp_vec, output, row_bytes.start);
        let body_start = row_bytes.start + cp.len();
        if row_bytes.end <= body_start || self.body_count == 0 || toks.is_empty() {
            return;
        }
        let (lp_written, rest) = if HAS_LP {
            self.decode_prefix_long_token0(
                SimdEmitter(simd),
                payload,
                toks,
                &mut output[body_start..row_bytes.end],
            )
        } else {
            (0, toks)
        };
        if rest.is_empty() {
            return;
        }
        let rest_start = body_start + lp_written;
        let emitter = SimdEmitter(simd);
        if row_bytes.end + 16 <= output.len() {
            let _ = self.decode_u12_stream_tier::<N, false, _>(
                emitter,
                payload,
                rest,
                &mut output[rest_start..],
            );
        } else {
            let _ = self.decode_u12_stream_tier::<N, true, _>(
                emitter,
                payload,
                rest,
                &mut output[rest_start..row_bytes.end],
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

    /// Unified single-stream decoder across `U8` and `U12` tiers, parameterized over exact tail
    /// handling (`EXACT`) and scalar vs. SIMD 16-byte phrase emission (`E`).
    #[inline(always)]
    fn decode_stream<const EXACT: bool, E: PhraseEmitter>(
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
            SymbolWidth::U8 => self.decode_u8_stream::<EXACT, _>(emitter, &payload[tokens], target),
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                self.decode_u12_stream_tier::<N, EXACT, _>(emitter, payload, tokens, target)
            }),
        }
    }

    /// Unified single-stream `U8` decoder (4-token 128B quads, 1-token 16B stores, and exact tail
    /// copies when `EXACT = true`), parameterized over scalar vs. SIMD emission.
    #[inline(always)]
    fn decode_u8_stream<const EXACT: bool, E: PhraseEmitter>(
        &self,
        emitter: E,
        compressed: &[u8],
        target: &mut [u8],
    ) -> usize {
        if compressed.is_empty() || self.body_count == 0 {
            return 0;
        }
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
            position += emit_four_tokens_128(emitter, unpack_u8_quad(*chunk), table, lens, window);
            token_index += 4;
        }
        if EXACT {
            while token_index < compressed.len() && position + 16 <= target.len() {
                let code = usize::from(compressed[token_index]);
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
                token_index += 1;
            }
            for &code in &compressed[token_index..] {
                let phrase = self.phrase(usize::from(code));
                target[position..position + phrase.len()].copy_from_slice(phrase);
                position += phrase.len();
            }
        } else {
            for &code in &compressed[token_index..] {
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
    fn decode_u12_stream_tier<const N: usize, const EXACT: bool, E: PhraseEmitter>(
        &self,
        emitter: E,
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
            emitter.store_16(&table[code0], &mut window[0..16]);
            let phrase0_len = usize::from(lens[code0] & PHRASE_LEN_BOUND_MASK);
            emitter.store_16(&table[code1], &mut window[phrase0_len..phrase0_len + 16]);
            position += phrase0_len + usize::from(lens[code1] & PHRASE_LEN_BOUND_MASK);
            byte_offset += 3;
            token_index += 2;
        }
        if EXACT {
            while token_index < token_end && position + 16 <= target.len() {
                let code = read_u12_token(payload, token_index) & mask;
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
                token_index += 1;
            }
            while token_index < token_end {
                let phrase = self.phrase(read_u12_token(payload, token_index));
                target[position..position + phrase.len()].copy_from_slice(phrase);
                position += phrase.len();
                token_index += 1;
            }
        } else {
            while token_index < token_end {
                let code = read_u12_token(payload, token_index) & mask;
                emitter.store_16(&table[code], &mut target[position..position + 16]);
                position += usize::from(lens[code]);
                token_index += 1;
            }
        }
        position
    }

    /// 4-quarter batched zero-bounds-check `fearless_simd` decoder for `U8` and `U12` body-only
    /// streams (`!self.has_long_prefixes()`).
    #[inline(always)]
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
        self.decode_four_quarter_impl::<S, false>(simd, payload, quarters);
    }

    /// 4-quarter batched `fearless_simd` decoder for `U8` and `U12` streams carrying self-delimiting
    /// token-0 `LongPrefix` codes (`code >= body_count`) without consulting per-row token counts.
    #[inline(always)]
    pub(crate) fn decode_four_quarter_long_prefix<S: Simd>(
        &self,
        simd: S,
        payload: &[u8],
        quarters: [(Range<usize>, &mut [u8]); 4],
    ) {
        self.decode_four_quarter_impl::<S, true>(simd, payload, quarters);
    }

    #[inline(always)]
    fn decode_four_quarter_impl<S: Simd, const HAS_LP: bool>(
        &self,
        simd: S,
        payload: &[u8],
        quarters: [(Range<usize>, &mut [u8]); 4],
    ) {
        if self.body_count == 0 || quarters.iter().all(|(tokens, _)| tokens.is_empty()) {
            return;
        }
        match self.width {
            SymbolWidth::U8 => self.decode_four_quarter_u8::<S, HAS_LP>(simd, payload, quarters),
            SymbolWidth::U12 => dispatch_u12_tier!(self.table_capacity(), N => {
                self.decode_four_quarter_u12_tier::<S, N, HAS_LP>(simd, payload, quarters)
            }),
        }
    }

    #[inline(always)]
    fn decode_four_quarter_u8<S: Simd, const HAS_LP: bool>(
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
        let tables = LpTables {
            sym: self,
            table,
            lens,
        };
        let streams = [
            &payload[tokens0.clone()],
            &payload[tokens1.clone()],
            &payload[tokens2.clone()],
            &payload[tokens3.clone()],
        ];
        let (decoded_tokens, [out_offset0, out_offset1, out_offset2, out_offset3]) =
            decode_four_quarter_quads::<S, 256, 4, 4, HAS_LP>(
                simd,
                tables,
                streams,
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
                |[chunk0, chunk1, chunk2, chunk3]| {
                    [
                        unpack_u8_quad(*chunk0),
                        unpack_u8_quad(*chunk1),
                        unpack_u8_quad(*chunk2),
                        unpack_u8_quad(*chunk3),
                    ]
                },
            );

        for (tokens, quarter_out, out_offset) in [
            (tokens0, quarter_out0, out_offset0),
            (tokens1, quarter_out1, out_offset1),
            (tokens2, quarter_out2, out_offset2),
            (tokens3, quarter_out3, out_offset3),
        ] {
            let tail = tokens.start + decoded_tokens..tokens.end;
            if HAS_LP {
                decode_lp_tail_stream::<S, 256, 4, 4>(
                    simd,
                    tables,
                    payload,
                    tail,
                    &mut quarter_out[out_offset..],
                    unpack_u8_quad,
                );
            } else {
                self.decode_u8_simd(simd, &payload[tail], &mut quarter_out[out_offset..]);
            }
        }
    }

    #[inline(always)]
    fn decode_four_quarter_u12_tier<S: Simd, const N: usize, const HAS_LP: bool>(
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
        let tables = LpTables {
            sym: self,
            table,
            lens,
        };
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
            decode_four_quarter_quads::<S, N, 8, 6, HAS_LP>(
                simd,
                tables,
                streams,
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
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
            let tail = tokens.start + decoded_tokens..tokens.end;
            if HAS_LP {
                let bit_shift = (tail.start & 1) * 4;
                decode_lp_tail_stream::<S, N, 8, 6>(
                    simd,
                    tables,
                    payload,
                    tail,
                    &mut quarter_out[out_offset..],
                    |chunk| unpack_u12_quad::<N>(chunk, bit_shift),
                );
            } else {
                self.decode_u12_stream_tier::<N, true, _>(
                    SimdEmitter(simd),
                    payload,
                    tail,
                    &mut quarter_out[out_offset..],
                );
            }
        }
    }

    /// Decode a `U8` token slice into `target` using 128B batched SIMD windows, falling back to
    /// 16B stores and then exact copies near the end.
    #[inline(always)]
    fn decode_u8_simd<S: Simd>(&self, simd: S, compressed: &[u8], target: &mut [u8]) {
        let _ = self.decode_u8_stream::<true, _>(SimdEmitter(simd), compressed, target);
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
    fn copy_slice(self, src: &[u8], dst: &mut [u8]);
}

#[derive(Clone, Copy)]
struct ScalarEmitter;

impl PhraseEmitter for ScalarEmitter {
    #[inline(always)]
    fn store_16(self, phrase: &[u8; 16], target: &mut [u8]) {
        target[..16].copy_from_slice(phrase);
    }

    #[inline(always)]
    fn copy_slice(self, src: &[u8], dst: &mut [u8]) {
        dst.copy_from_slice(src);
    }
}

#[derive(Clone, Copy)]
struct SimdEmitter<S: Simd>(S);

impl<S: Simd> PhraseEmitter for SimdEmitter<S> {
    #[inline(always)]
    fn store_16(self, phrase: &[u8; 16], target: &mut [u8]) {
        u8x16::from_slice(self.0, phrase).store_slice(&mut target[..16]);
    }

    #[inline(always)]
    fn copy_slice(self, src: &[u8], dst: &mut [u8]) {
        copy_long_prefix_simd(self.0, src, dst);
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

/// Run the batched 4-quarter SIMD loop, advancing each quarter by `STRIDE` input bytes (4 tokens)
/// per `W`-byte chunk.
///
/// - `HAS_LP = false`: zero-bounds-check 128B-window SIMD emission until any quarter runs out of
///   input chunks or 128B output headroom.
/// - `HAS_LP = true`: per-quarter independent `code < body_count` branch across interleaved quads
///   with zero cross-quarter branch coupling.
///
/// Returns `(decoded_tokens_per_quarter, out_offsets)`.
#[inline(always)]
fn decode_four_quarter_quads<
    S: Simd,
    const N: usize,
    const W: usize,
    const STRIDE: usize,
    const HAS_LP: bool,
>(
    simd: S,
    tables: LpTables<'_, N>,
    streams: [&[u8]; 4],
    [quarter_out0, quarter_out1, quarter_out2, quarter_out3]: [&mut [u8]; 4],
    unpack: impl Fn([&[u8; W]; 4]) -> [[usize; 4]; 4],
) -> (usize, [usize; 4]) {
    let mut quad_count = 0usize;
    let mut offsets = [0usize; 4];

    if !HAS_LP {
        // Batch 4 tokens per quarter into a proven 128B output window so LLVM elides every
        // per-token table and slice bounds check in safe Rust.
        while let Some(chunks) = four_quarter_chunks::<W>(streams, [quad_count * STRIDE; 4]) {
            let Some(windows) = four_quarter_windows(
                [
                    &mut *quarter_out0,
                    &mut *quarter_out1,
                    &mut *quarter_out2,
                    &mut *quarter_out3,
                ],
                offsets,
            ) else {
                break;
            };

            let advance = emit_four_tokens_four_quarter_128_simd(
                simd,
                unpack(chunks),
                tables.table,
                tables.lens,
                windows,
            );
            offsets[0] += advance[0];
            offsets[1] += advance[1];
            offsets[2] += advance[2];
            offsets[3] += advance[3];
            quad_count += 1;
        }
    } else {
        let body_count = usize::from(tables.sym.body_count);
        while let Some(chunks) = four_quarter_chunks::<W>(streams, [quad_count * STRIDE; 4]) {
            let codes = unpack(chunks);
            let all_body = codes.iter().all(|q| {
                q[0] < body_count && q[1] < body_count && q[2] < body_count && q[3] < body_count
            });
            if all_body
                && let Some(windows) = four_quarter_windows(
                    [quarter_out0, quarter_out1, quarter_out2, quarter_out3],
                    offsets,
                )
            {
                let advance = emit_four_tokens_four_quarter_128_simd(
                    simd,
                    codes,
                    tables.table,
                    tables.lens,
                    windows,
                );
                offsets[0] += advance[0];
                offsets[1] += advance[1];
                offsets[2] += advance[2];
                offsets[3] += advance[3];
            } else {
                for k in 0..4 {
                    emit_lp_or_body(simd, tables, codes[0][k], quarter_out0, &mut offsets[0]);
                    emit_lp_or_body(simd, tables, codes[1][k], quarter_out1, &mut offsets[1]);
                    emit_lp_or_body(simd, tables, codes[2][k], quarter_out2, &mut offsets[2]);
                    emit_lp_or_body(simd, tables, codes[3][k], quarter_out3, &mut offsets[3]);
                }
            }
            quad_count += 1;
        }
    }

    (quad_count * 4, offsets)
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

/// Borrowed `SymbolTable` + power-of-two padded decode arrays for `LongPrefix`-aware SIMD loops.
#[derive(Clone, Copy)]
struct LpTables<'a, const N: usize> {
    sym: &'a SymbolTable,
    table: &'a [[u8; 16]; N],
    lens: &'a [u8; N],
}

/// Emit one token that may be either a `table16` body phrase (`code < body_count`) or a
/// self-delimiting token-0 `LongPrefix` (`code >= body_count`), checking only this stream's own
/// code so quarters have zero cross-quarter branch coupling.
#[inline(always)]
fn emit_lp_or_body<S: Simd, const N: usize>(
    simd: S,
    tables: LpTables<'_, N>,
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
        copy_long_prefix_simd(simd, prefix, &mut out[p..p + prefix.len()]);
        *pos = p + prefix.len();
    }
}

/// Unified single-stream `LongPrefix`-aware SIMD decoder for `U8` (`W = 4, STRIDE = 4`) and `U12`
/// (`W = 8, STRIDE = 6`), used by [`SymbolTable::decode_tokens_long_prefix_simd`] and the
/// 4-quarter `LongPrefix` tail.
#[inline(always)]
fn decode_lp_tail_stream<S: Simd, const N: usize, const W: usize, const STRIDE: usize>(
    simd: S,
    tables: LpTables<'_, N>,
    payload: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
    unpack: impl Fn([u8; W]) -> [usize; 4],
) {
    let stream = if W == 4 {
        &payload[tokens.clone()]
    } else {
        u12_quad_stream(payload, tokens.start, tokens.end)
    };
    let mut quad_count = 0usize;
    let mut pos = 0usize;
    while let Some(chunk) = stream
        .get(quad_count * STRIDE..)
        .and_then(|slice| slice.first_chunk::<W>())
    {
        for code in unpack(*chunk) {
            emit_lp_or_body(simd, tables, code, target, &mut pos);
        }
        quad_count += 1;
    }
    // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
    let mask = N - 1;
    for tok_idx in tokens.start + quad_count * 4..tokens.end {
        let code = if W == 4 {
            usize::from(payload[tok_idx])
        } else {
            read_u12_token(payload, tok_idx) & mask
        };
        emit_lp_or_body(simd, tables, code, target, &mut pos);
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

                let mut out = vec![0xAAu8; expected.len()];
                table.decode_random_access_tokens::<true>(&compressed, 0..count, &mut out);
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
    fn four_quarter_long_prefix_matches_reference_u8_and_u12() {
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

            for shift in [0usize, 1, 2, 3] {
                let (q1, q2, q3) = (40 + shift, 80 + shift, 120 + shift);
                let mut q_out = vec![0x5Au8; fx.expected.len()];
                let (o1, o2, o3) = (
                    fx.row_byte_ends[q1] as usize,
                    fx.row_byte_ends[q2] as usize,
                    fx.row_byte_ends[q3] as usize,
                );
                let (t1, t2, t3) = (
                    fx.row_tok_ends[q1] as usize,
                    fx.row_tok_ends[q2] as usize,
                    fx.row_tok_ends[q3] as usize,
                );
                let (first_half, second_half) = q_out.split_at_mut(o2);
                let (out0, out1) = first_half.split_at_mut(o1);
                let (out2, out3) = second_half.split_at_mut(o3 - o2);
                dispatch!(Level::new(), simd => {
                    fx.table.decode_four_quarter_long_prefix(
                        simd,
                        &fx.payload,
                        [
                            (0..t1, out0),
                            (t1..t2, out1),
                            (t2..t3, out2),
                            (t3..tok_count, out3),
                        ],
                    );
                });
                assert_eq!(q_out, fx.expected, "width={width:?} shift={shift}");
            }
        }
    }

    #[test]
    fn copy_long_prefix_simd_covers_all_length_boundaries() {
        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 272] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let mut dst = vec![0xA5u8; len + 8];
            dispatch!(Level::new(), simd => {
                copy_long_prefix_simd(simd, &src, &mut dst[..len]);
            });
            assert_eq!(&dst[..len], src.as_slice(), "len={len}");
            assert!(
                dst[len..].iter().all(|&b| b == 0xA5),
                "sentinel overwritten for len={len}"
            );
        }
    }

    #[test]
    fn decode_prefixed_rows_simd_covers_cp_tiers_empty_tails_and_long_prefix() {
        let lp_list: [&[u8]; 3] = [
            b"https://service.example.org/v1/",
            b"arn:aws:lambda:us-west-2:123456789012:function:",
            &[b'Q'; 96],
        ];
        for (width, body_count) in [(SymbolWidth::U8, 48usize), (SymbolWidth::U12, 300usize)] {
            let fx = build_lp_stream_fixture(width, body_count, &lp_list);
            let total_rows = fx.row_byte_ends.len();
            let mut tok_starts = Vec::with_capacity(total_rows + 1);
            tok_starts.push(0usize);
            for &end in &fx.row_tok_ends {
                tok_starts.push(end as usize);
            }
            let mut byte_starts = Vec::with_capacity(total_rows + 1);
            byte_starts.push(0usize);
            for &end in &fx.row_byte_ends {
                byte_starts.push(end as usize);
            }

            for cp_len in [1usize, 7, 15, 16, 17, 64] {
                let cp: Vec<u8> = (0..cp_len).map(|i| b'a' + (i % 26) as u8).collect();
                // Interleave empty rows (including trailing empty rows after a short last row).
                let mut expected = Vec::new();
                let mut row_offsets = vec![0u32];
                let mut row_toks: Vec<Range<usize>> = Vec::new();
                for r in 0..total_rows {
                    if r % 19 == 0 {
                        // Empty / NULL row
                        row_offsets.push(expected.len() as u32);
                        row_toks.push(0..0);
                    }
                    expected.extend_from_slice(&cp);
                    expected.extend_from_slice(&fx.expected[byte_starts[r]..byte_starts[r + 1]]);
                    row_offsets.push(expected.len() as u32);
                    row_toks.push(tok_starts[r]..tok_starts[r + 1]);
                }
                // Trailing exact-cp row + trailing empty rows (tests <16B slack tail).
                expected.extend_from_slice(&cp);
                row_offsets.push(expected.len() as u32);
                row_toks.push(0..0);
                for _ in 0..3 {
                    row_offsets.push(expected.len() as u32);
                    row_toks.push(0..0);
                }

                let mut out = vec![0x5Au8; expected.len()];
                let mut cursor = 0usize;
                dispatch!(Level::new(), simd => {
                    fx.table.decode_prefixed_rows_simd(
                        simd,
                        (&fx.payload, &cp),
                        (&mut out, &row_offsets),
                        |buf| {
                            if cursor >= row_toks.len() {
                                return 0;
                            }
                            let take = (row_toks.len() - cursor).min(64);
                            // Only feed contiguous single-row chunks when empty rows break contiguity.
                            let mut n = 0usize;
                            while n < take && cursor + n < row_toks.len() {
                                let r = &row_toks[cursor + n];
                                if n > 0 && r.start != buf[n] {
                                    break;
                                }
                                buf[n] = r.start;
                                buf[n + 1] = r.end;
                                n += 1;
                            }
                            cursor += n;
                            n
                        },
                    );
                });
                assert_eq!(out, expected, "width={width:?} cp_len={cp_len}");
            }
        }
    }
}
