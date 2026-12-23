use std::ops::{ControlFlow, Range};

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use super::RangeOut;
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout};
use crate::page::repr::{
    FramedPage, GroupLens, PageValidity, ParsedRadixMeta, RadixGroupBuf, RadixGroupCtx,
    RawPayloadView, SymbolPayloadView, delta16_backward_walk, for_each_packed_range_chunk,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{
    PreloadedPrefix, SIMD_INLINE_COPY_MAX, SIMD_SLOP, copy_simd_inline, padded_tail_copy,
};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

// ================================================================================================
// Framed range decoders (`Direct` and `Delta16`)
// ================================================================================================

pub(super) fn decode_framed_range(
    fp: FramedPage<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> Result<u32, FrseError> {
    let row_lens = fp.row_lens()?;
    let cp = fp.const_prefix();
    let r = (range.start as usize)..(range.end as usize);
    let plens = fp.delta16_prefix_lens()?;

    match fp.layout.residuals {
        ResidualLayout::Empty => Ok(0),
        ResidualLayout::Raw { payload } => {
            let raw_view = fp.raw_view(payload)?;
            Ok(match plens {
                Some(plens) => decode_delta16_raw_range(raw_view, row_lens, plens, cp, r, out),
                None => decode_direct_raw_range(raw_view, row_lens, cp, r, out),
            })
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = fp.symbol_view(payload)?;
            Ok(fp.with_symbol_table(symbol_table, |table| match plens {
                Some(plens) => decode_delta16_symbol_range(
                    Delta16SymSrc {
                        table,
                        sym_view,
                        row_lens,
                        plens,
                    },
                    cp,
                    r,
                    out,
                ),
                None => decode_direct_symbol_range(table, sym_view, row_lens, cp, r, out),
            }))
        }
        ResidualLayout::Radix { .. } => fp.with_radix_ctx(|ctx| match plens {
            None => decode_direct_radix_range(ctx, row_lens, r, out),
            Some(plens) => decode_delta16_radix_range(ctx, row_lens, plens, r, out),
        }),
        ResidualLayout::RowLz { payload } => {
            let lz_view = fp.row_lz_view(payload)?;
            Ok(match plens {
                None => decode_direct_row_lz_range(lz_view, row_lens, cp, r, out),
                Some(plens) => decode_delta16_row_lz_range(lz_view, row_lens, plens, cp, r, out),
            })
        }
    }
}

pub(super) fn decode_direct_row_lz_range(
    lz_view: RowLzPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let cp_len = cp.len();
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut cur = range.start;
    while cur < range.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
        let take = (glen - lane).min(range.end - cur);
        for idx in lane..lane + take {
            let rlen = rlen_buf[idx] as usize;
            if rlen > 0 {
                if cp_len > 0 {
                    out.output[write_off..write_off + cp_len].copy_from_slice(cp);
                }
                let res_len = rlen - cp_len;
                if res_len > 0 {
                    lz_view.decode_span_padded(
                        comp_offs[idx]..comp_offs[idx + 1],
                        &mut out.output[write_off + cp_len..],
                        res_len,
                    );
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        cur += take;
    }
    narrow(write_off)
}

pub(super) fn decode_delta16_row_lz_range(
    lz_view: RowLzPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let mut chain = Delta16Chain::new(cp, out);
    let mut gbuf = GroupLens::new();
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut cur = range.start;
    while cur < range.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = gbuf.unpack(g, row_lens, Some(plens));
        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
        let take = (glen - lane).min(range.end - cur);
        for idx in lane..lane + take {
            chain.push_lane(
                &gbuf,
                idx,
                |k, d| {
                    let _ = lz_view.decode_span_prefix(comp_offs[k]..comp_offs[k + 1], d);
                },
                |res_len, dst| {
                    lz_view.decode_span_padded(comp_offs[idx]..comp_offs[idx + 1], dst, res_len);
                },
            );
        }
        cur += take;
    }
    chain.written_u32()
}

/// Shared output state for in-place `Delta16` forward lane chaining and tile assembly.
pub(super) struct Delta16Chain<'a> {
    cp: &'a [u8],
    output: &'a mut [u8],
    row_offsets: &'a mut [u32],
    write_off: u64,
    out_row: u64,
    prev_body_start: Option<u64>,
}

impl<'a> Delta16Chain<'a> {
    #[inline(always)]
    pub(super) fn new(cp: &'a [u8], out: RangeOut<'a>) -> Self {
        Self {
            cp,
            output: out.output,
            row_offsets: out.row_offsets,
            write_off: 0,
            out_row: 0,
            prev_body_start: None,
        }
    }

    #[inline(always)]
    pub(super) fn written_u32(&self) -> u32 {
        narrow(u64_to_usize(self.write_off))
    }

    /// Decode one `Delta16` lane into `self.output`, chaining from `prev_body_start` when
    /// available or falling back to `O(|row|)` backward-skip for unaligned group starts.
    /// Passes `(res_len, &mut output[body_start + plen..])` (with full trailing slack) to
    /// `fill_suffix` so SIMD radix decoders can take their wide-store fast path.
    #[inline(always)]
    pub(super) fn push_lane(
        &mut self,
        gbuf: &GroupLens,
        idx: usize,
        mut fill_prefix: impl FnMut(usize, &mut [u8]),
        fill_suffix: impl FnOnce(usize, &mut [u8]),
    ) {
        if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
            self.prev_body_start = None;
        }
        let rlen = gbuf.rlens[idx] as usize;
        let mut write_off = u64_to_usize(self.write_off);
        if rlen > 0 {
            let row_start = write_off;
            let cp_len = self.cp.len();
            if cp_len > 0 {
                self.output[row_start..row_start + cp_len].copy_from_slice(self.cp);
            }
            let body_start = row_start + cp_len;
            let body_len = rlen - cp_len;
            if body_len > 0 {
                let plen = gbuf.plens[idx] as usize;
                let res_len = body_len - plen;
                if plen > 0 {
                    if let Some(pstart) = self.prev_body_start.map(u64_to_usize) {
                        self.output.copy_within(pstart..pstart + plen, body_start);
                    } else {
                        let _ = delta16_backward_walk(
                            &gbuf.rlens,
                            &gbuf.plens,
                            narrow(cp_len),
                            idx,
                            plen,
                            |k, pk, needed| {
                                fill_prefix(
                                    k,
                                    &mut self.output[body_start + pk..body_start + needed],
                                );
                                ControlFlow::Continue(())
                            },
                        );
                    }
                }
                if res_len > 0 {
                    fill_suffix(res_len, &mut self.output[body_start + plen..]);
                }
                self.prev_body_start = Some(body_start as u64);
            }
            write_off = row_start + rlen;
            self.write_off = write_off as u64;
        }
        self.out_row += 1;
        self.row_offsets[u64_to_usize(self.out_row)] = narrow(write_off);
    }

    /// Tight L1d-streaming assembly of an aligned `Delta16 + Symbol` 2-half tile.
    ///
    /// Uses slop-padded 16B/32B SIMD loads/stores for short prefix/suffix runs (`<= 32 B`) so
    /// common `Delta16` chains avoid libc `memmove`/`memcpy` calls. `suf_buf` must carry
    /// `SIMD_SLOP` trailing bytes whenever `suf_len > 0`.
    #[inline(never)]
    pub(super) fn assemble_tile<S: Simd>(
        &mut self,
        simd: S,
        tile_start: usize,
        (tile_rlens, tile_plens): (&[u32], &[u32]),
        (suf_buf, suf_len): (&[u8], usize),
    ) {
        assert_eq!(
            tile_rlens.len(),
            tile_plens.len(),
            "Delta16 tile rlens/plens length mismatch"
        );
        assert!(
            tile_start.is_multiple_of(DELTA16_GROUP_SIZE),
            "Delta16 bulk tile must begin on a DELTA16_GROUP_SIZE leader boundary"
        );
        assert!(
            suf_len == 0 || suf_buf.len() >= suf_len + SIMD_SLOP,
            "Delta16 assemble_tile requires SIMD_SLOP trailing headroom on suf_buf"
        );
        simd.vectorize(
            #[inline(always)]
            || {
                let cp_len = self.cp.len();
                let cp_vec = PreloadedPrefix::new(simd, self.cp);
                let out_len = self.output.len();
                let mut suf_pos = 0usize;
                let mut write_off = u64_to_usize(self.write_off);
                let mut out_row = u64_to_usize(self.out_row);
                let mut prev_body_start = self.prev_body_start.map(u64_to_usize);
                for (idx, (&rlen_u32, &plen_u32)) in tile_rlens.iter().zip(tile_plens).enumerate() {
                    if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
                        prev_body_start = None;
                    }
                    let rlen = rlen_u32 as usize;
                    if rlen > 0 {
                        let row_start = write_off;
                        if cp_len > 0 {
                            cp_vec.write(simd, self.cp, self.output, row_start);
                        }
                        let body_start = row_start + cp_len;
                        let body_len = rlen - cp_len;
                        if body_len > 0 {
                            let plen = plen_u32 as usize;
                            let res_len = body_len - plen;
                            if plen > 0 {
                                let pstart = prev_body_start
                                    .expect("aligned Delta16 group chains off previous row");
                                copy_delta16_prefix(simd, self.output, pstart, body_start, plen);
                            }
                            if res_len > 0 {
                                let suf_dst = body_start + plen;
                                copy_slop_short(
                                    simd,
                                    suf_buf,
                                    suf_pos,
                                    self.output,
                                    (suf_dst, res_len, out_len),
                                );
                                suf_pos += res_len;
                            }
                            prev_body_start = Some(body_start);
                        }
                        write_off = row_start + rlen;
                    }
                    out_row += 1;
                    self.row_offsets[out_row] = narrow(write_off);
                }
                assert_eq!(
                    suf_pos, suf_len,
                    "Delta16 tile assembly must consume every decoded suffix byte"
                );
                self.write_off = write_off as u64;
                self.out_row = out_row as u64;
                self.prev_body_start = prev_body_start.map(|v| v as u64);
            },
        );
    }
}

/// Copy `plen` non-overlapping prefix bytes from `output[pstart..]` into `output[body_start..]`.
/// For `<= 32 B` with output slop, loads into SIMD registers before storing so even if
/// `pstart + 16 > body_start` the over-read never aliases the destination write. For
/// `16..=SIMD_INLINE_COPY_MAX` B, splits at `body_start` and runs an inline 32B/16B SIMD loop
/// without libc `memcpy` call overhead.
#[inline(always)]
fn copy_delta16_prefix<S: Simd>(
    simd: S,
    output: &mut [u8],
    pstart: usize,
    body_start: usize,
    plen: usize,
) {
    if plen <= 16 && body_start + 16 <= output.len() {
        let v0 = u8x16::from_slice(simd, &output[pstart..pstart + 16]);
        v0.store_slice(&mut output[body_start..body_start + 16]);
    } else if plen <= 32 && body_start + 32 <= output.len() {
        let v0 = u8x16::from_slice(simd, &output[pstart..pstart + 16]);
        let v1 = u8x16::from_slice(simd, &output[pstart + 16..pstart + 32]);
        v0.store_slice(&mut output[body_start..body_start + 16]);
        v1.store_slice(&mut output[body_start + 16..body_start + 32]);
    } else {
        // `pstart + plen <= body_start` by Delta16 invariant: split proves non-overlap.
        let (prev_part, cur_part) = output.split_at_mut(body_start);
        if (16..=SIMD_INLINE_COPY_MAX).contains(&plen) {
            copy_simd_inline(
                simd,
                &prev_part[pstart..pstart + plen],
                &mut cur_part[..plen],
            );
        } else {
            cur_part[..plen].copy_from_slice(&prev_part[pstart..pstart + plen]);
        }
    }
}

/// Copy `len` bytes from slop-padded `src[src_off..]` to `dst[dst_off..]`, using 16B/32B SIMD
/// stores for `<= 32 B` and an inline 32B/16B SIMD loop for `16..=SIMD_INLINE_COPY_MAX` B
/// (zero `memcpy` calls).
#[inline(always)]
fn copy_slop_short<S: Simd>(
    simd: S,
    src: &[u8],
    src_off: usize,
    dst: &mut [u8],
    (dst_off, len, dst_len): (usize, usize, usize),
) {
    if len <= 16 && dst_off + 16 <= dst_len {
        u8x16::from_slice(simd, &src[src_off..src_off + 16])
            .store_slice(&mut dst[dst_off..dst_off + 16]);
    } else if len <= 32 && dst_off + 32 <= dst_len {
        u8x16::from_slice(simd, &src[src_off..src_off + 16])
            .store_slice(&mut dst[dst_off..dst_off + 16]);
        u8x16::from_slice(simd, &src[src_off + 16..src_off + 32])
            .store_slice(&mut dst[dst_off + 16..dst_off + 32]);
    } else if (16..=SIMD_INLINE_COPY_MAX).contains(&len) {
        copy_simd_inline(
            simd,
            &src[src_off..src_off + len],
            &mut dst[dst_off..dst_off + len],
        );
    } else {
        dst[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
    }
}

pub(super) fn decode_direct_raw_range(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    if cp.is_empty() {
        let raw_start = row_lens.offset_at(range.start) as usize;
        let raw_end = row_lens.offset_at(range.end) as usize;
        out.output[..raw_end - raw_start].copy_from_slice(&raw_view.data[raw_start..raw_end]);
        let mut write_off = 0u32;
        let mut out_row = 0usize;
        // Validated page total uncompressed bytes are bounded by `BLOCK_UNCOMPRESSED_BYTES_MAX <=
        // u32::MAX`, so cumulative sums of `row_lens` never overflow `u32`.
        for_each_packed_range_chunk(row_lens, range, |chunk| {
            let dst = &mut out.row_offsets[out_row + 1..out_row + 1 + chunk.len()];
            for (slot, &rlen) in dst.iter_mut().zip(chunk) {
                write_off = write_off.wrapping_add(rlen);
                *slot = write_off;
            }
            out_row += chunk.len();
        });
        return write_off;
    }
    let cp_len: u32 = narrow(cp.len());
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut len_buf);
        let mut raw_pos = raw_view.group_offset(g, row_lens, None);
        for &rl in &len_buf[..lane] {
            raw_pos += RawPayloadView::row_res_len(rl, cp_len, 0);
        }
        let take = (glen - lane).min(range.end - row);
        for &rlen_u32 in &len_buf[lane..lane + take] {
            let rlen = rlen_u32 as usize;
            if rlen > 0 {
                out.output[write_off..write_off + cp.len()].copy_from_slice(cp);
                let body_len = rlen - cp.len();
                if body_len > 0 {
                    out.output[write_off + cp.len()..write_off + rlen]
                        .copy_from_slice(&raw_view.data[raw_pos..raw_pos + body_len]);
                    raw_pos += body_len;
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

pub(super) fn decode_delta16_raw_range(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let mut chain = Delta16Chain::new(cp, out);
    let mut row = range.start;
    let mut gbuf = GroupLens::new();
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen =
            raw_view.unpack_group_offsets(g, row_lens, Some(plens), &mut gbuf, &mut raw_offs);
        let take = (glen - lane).min(range.end - row);
        for idx in lane..lane + take {
            chain.push_lane(
                &gbuf,
                idx,
                |k, dst| dst.copy_from_slice(&raw_view.data[raw_offs[k]..raw_offs[k] + dst.len()]),
                |res_len, dst| {
                    dst[..res_len]
                        .copy_from_slice(&raw_view.data[raw_offs[idx]..raw_offs[idx + 1]]);
                },
            );
        }
        row += take;
    }
    chain.written_u32()
}

// ================================================================================================
// Symbol SIMD decoders (`Direct` 2-half plain, direct-to-output `const_prefix`, tiled `Delta16`)
// ================================================================================================

#[inline(never)]
pub(super) fn decode_direct_symbol_range(
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    let mut min_rlen = u32::MAX;
    // Validated page total uncompressed bytes are bounded by `BLOCK_UNCOMPRESSED_BYTES_MAX <=
    // u32::MAX`, so cumulative sums of `row_lens` never overflow `u32`.
    for_each_packed_range_chunk(row_lens, range.clone(), |chunk| {
        let dst = &mut out.row_offsets[out_row + 1..out_row + 1 + chunk.len()];
        for (slot, &rlen) in dst.iter_mut().zip(chunk) {
            min_rlen = min_rlen.min(rlen);
            write_off = write_off.wrapping_add(rlen);
            *slot = write_off;
        }
        out_row += chunk.len();
    });
    let total_out = write_off as usize;
    if total_out == 0 {
        return 0;
    }
    let no_empty = min_rlen as usize >= cp.len();
    dispatch!(Level::new(), simd => {
        if cp.is_empty() {
            decode_direct_symbol_plain(
                simd,
                table,
                sym_view,
                range,
                out.output,
                out.row_offsets,
            );
        } else {
            let mut body_scratch = Vec::new();
            decode_direct_symbol_prefixed(
                simd,
                (table, sym_view),
                (cp, no_empty),
                range,
                out,
                &mut body_scratch,
            );
        }
    });
    write_off
}

/// Minimum output bytes to engage 4-way quarter-chunk parallel `Symbol` decoding (each quarter
/// receives at least ~512 bytes so the 128B SIMD window loop dominates).
const SYMBOL_4Q_MIN_BYTES: usize = 2048;

#[inline]
pub(super) fn decode_direct_symbol_plain<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &[u32],
) {
    let n = range.end - range.start;
    let total_out = row_offsets[n];
    if !table.has_long_prefixes() && total_out as usize >= SYMBOL_4Q_MIN_BYTES && n >= 4 {
        let offs = &row_offsets[..=n];
        let q1 = offs.partition_point(|&off| off < total_out / 4);
        let q2 = q1 + offs[q1..].partition_point(|&off| off < total_out / 2);
        let q3 = q2 + offs[q2..].partition_point(|&off| off < (total_out / 4) * 3);
        let b1 = row_offsets[q1] as usize;
        let b2 = row_offsets[q2] as usize;
        let b3 = row_offsets[q3] as usize;
        let b4 = total_out as usize;
        if b1 >= 128 && b2 - b1 >= 128 && b3 - b2 >= 128 && b4 - b3 >= 128 && b4 <= output.len() {
            let t0 = sym_view.tok_offset_at(range.start);
            let t1 = sym_view.tok_offset_at(range.start + q1);
            let t2 = sym_view.tok_offset_at(range.start + q2);
            let t3 = sym_view.tok_offset_at(range.start + q3);
            let t4 = sym_view.tok_offset_at(range.end);
            let (o0, rest) = output.split_at_mut(b1);
            let (o1, rest) = rest.split_at_mut(b2 - b1);
            let (o2, o3) = rest.split_at_mut(b3 - b2);
            table.decode_four_quarter(
                simd,
                sym_view.stream,
                [(t0..t1, o0), (t1..t2, o1), (t2..t3, o2), (t3..t4, o3)],
            );
            return;
        }
    }
    let midpoint = (total_out as usize >= SYMBOL_2H_MIN_BYTES && n >= 2)
        .then(|| {
            // Byte-balanced midpoint split over monotonic `row_offsets[..=n]` so skewed/bimodal
            // or null-clustered pages keep both halves busy instead of draining single-stream.
            let offs = &row_offsets[..=n];
            let mid_row = offs.partition_point(|&off| off < total_out / 2).min(n);
            let mid_byte = row_offsets[mid_row] as usize;
            (mid_byte >= 128
                && mid_byte <= output.len()
                && (total_out as usize)
                    .checked_sub(mid_byte)
                    .is_some_and(|rem| rem >= 128))
            .then_some((mid_row, mid_byte))
        })
        .flatten();
    decode_symbol_2h_or_span(simd, table, sym_view, range, output, midpoint);
}

/// Maximum decoded body bytes per L1D-resident tile in [`decode_direct_symbol_prefixed`].
/// `16 KiB` fits inside 64 KiB L1D alongside `U8`/`U12` lookup tables while giving the 2-half
/// symbol decoder `8 KiB` per half (~2,000+ tokens) with zero per-row `TOK_LENS` unpacking.
const PREFIXED_TILE_BODY_MAX: usize = 16 * 1024;

/// Plan one L1D-bounded body tile over `row_offsets[start_rel..]` and compute its byte-balanced
/// 2-half midpoint when the tile is large enough for 2-half SIMD decoding.
///
/// When `no_empty` is true (every row in `row_offsets` has `row_len >= cp_len`), cumulative body
/// bytes at any index `k` equal `(row_offsets[k] - row_offsets[start_rel]) - (k - start_rel) *
/// cp_len`, reducing both tile sizing and midpoint lookup from `O(tile_rows)` linear scans to two
/// `O(log N)` binary searches.
struct PrefixedTilePlan {
    rel_end_row: u32,
    body_bytes: u32,
    /// `(mid_row_offset, mid_body_bytes)` split for 2-half SIMD decoding.
    midpoint: Option<(u32, u32)>,
}

#[inline]
fn plan_prefixed_tile(
    row_offsets: &[u32],
    cp_len: usize,
    start_rel: usize,
    no_empty: bool,
) -> PrefixedTilePlan {
    assert!(
        start_rel + 1 < row_offsets.len(),
        "plan_prefixed_tile requires non-empty remaining range"
    );
    if no_empty {
        plan_prefixed_tile_no_empty(row_offsets, cp_len, start_rel)
    } else {
        plan_prefixed_tile_general(row_offsets, cp_len, start_rel)
    }
}

#[inline]
fn plan_prefixed_tile_no_empty(
    row_offsets: &[u32],
    cp_len: usize,
    start_rel: usize,
) -> PrefixedTilePlan {
    let n = row_offsets.len() - 1;
    let base_off = row_offsets[start_rel] as usize;
    let body_at =
        |k: usize| -> usize { (row_offsets[k] as usize - base_off) - (k - start_rel) * cp_len };
    // Binary search the largest `k in (start_rel + 1)..=n` with `body_at(k) <= PREFIXED_TILE_BODY_MAX`.
    let mut lo = start_rel + 1;
    let mut hi = n + 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if body_at(mid) <= PREFIXED_TILE_BODY_MAX {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let rel_end = (lo - 1).max(start_rel + 1);
    let tile_body = body_at(rel_end);
    let tile_rows = rel_end - start_rel;
    let midpoint = if tile_body >= SYMBOL_2H_MIN_BYTES && tile_rows >= 2 {
        let target = tile_body / 2;
        let mut mlo = start_rel + 1;
        let mut mhi = rel_end;
        while mlo < mhi {
            let mid = mlo + (mhi - mlo) / 2;
            if body_at(mid) < target {
                mlo = mid + 1;
            } else {
                mhi = mid;
            }
        }
        let acc = body_at(mlo);
        let mid_row = mlo - start_rel;
        (mid_row < tile_rows && acc >= 128 && tile_body - acc >= 128)
            .then_some((narrow(mid_row), narrow(acc)))
    } else {
        None
    };
    PrefixedTilePlan {
        rel_end_row: narrow(rel_end),
        body_bytes: narrow(tile_body),
        midpoint,
    }
}

#[inline]
fn plan_prefixed_tile_general(
    row_offsets: &[u32],
    cp_len: usize,
    start_rel: usize,
) -> PrefixedTilePlan {
    let n = row_offsets.len() - 1;
    let mut rel_end = start_rel;
    let mut tile_body = 0usize;
    while rel_end < n {
        let row_len = (row_offsets[rel_end + 1] - row_offsets[rel_end]) as usize;
        let body_len = row_len.saturating_sub(cp_len);
        if rel_end > start_rel && tile_body + body_len > PREFIXED_TILE_BODY_MAX {
            break;
        }
        tile_body += body_len;
        rel_end += 1;
    }
    let tile_rows = rel_end - start_rel;
    let midpoint = if tile_body >= SYMBOL_2H_MIN_BYTES && tile_rows >= 2 {
        let target = tile_body / 2;
        let mut acc = 0usize;
        let mut mid = None;
        for i in 0..tile_rows {
            let row_len = (row_offsets[start_rel + i + 1] - row_offsets[start_rel + i]) as usize;
            acc += row_len.saturating_sub(cp_len);
            if acc >= target {
                let mid_row = i + 1;
                if mid_row < tile_rows && acc >= 128 && tile_body - acc >= 128 {
                    mid = Some((narrow(mid_row), narrow(acc)));
                }
                break;
            }
        }
        mid
    } else {
        None
    };
    PrefixedTilePlan {
        rel_end_row: narrow(rel_end),
        body_bytes: narrow(tile_body),
        midpoint,
    }
}

/// Scatter `const_prefix` + contiguous L1D-hot `body_buf` into `output` using inline SIMD copies
/// for short and medium bodies (`<= SIMD_INLINE_COPY_MAX`, zero `memcpy` calls).
#[inline(never)]
fn scatter_prefixed_tile<S: Simd>(
    simd: S,
    cp: &[u8],
    body_buf: &[u8],
    output: &mut [u8],
    row_offsets: &[u32],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cp_len = cp.len();
            let cp_vec = PreloadedPrefix::new(simd, cp);
            let mut src_off = 0usize;
            for pair in row_offsets.windows(2) {
                let row_start = pair[0] as usize;
                let row_end = pair[1] as usize;
                if row_end <= row_start {
                    continue;
                }
                cp_vec.write(simd, cp, output, row_start);
                let body_start = row_start + cp_len;
                if row_end <= body_start {
                    continue;
                }
                let body_len = row_end - body_start;
                copy_slop_short(
                    simd,
                    body_buf,
                    src_off,
                    output,
                    (body_start, body_len, output.len()),
                );
                src_off += body_len;
            }
        },
    );
}

/// Maximum average decoded body bytes per row for which the 2-pass L1D-tiled 2-half batch decode +
/// inline SIMD scatter beats single-pass per-row decoding. Derived from `PREFIXED_TILE_BODY_MAX`
/// (`16 KiB`) and `SIMD_INLINE_COPY_MAX` (`512 B`): up to `256 B` average body keeps `>= 64` rows
/// per 16 KiB tile and stays inside the inline SIMD copy ceiling so continuous 2-half 0-spill SIMD
/// decode + L1d-hot scatter beats single-stream per-row decode without unpacking per-row
/// `TOK_LENS`; above `256 B` (or with token-0 `LongPrefix`es, where single-pass peels token-0 once
/// per row without per-quad LP checks), single-pass direct decode avoids copying long bodies twice.
const PREFIXED_TILED_AVG_BODY_MAX: usize = 256;

#[inline]
fn decode_direct_symbol_prefixed_tiled<S: Simd>(
    simd: S,
    (table, sym_view): (&SymbolTable, SymbolPayloadView<'_>),
    (cp, no_empty): (&[u8], bool),
    range: Range<usize>,
    out: RangeOut<'_>,
    body_scratch: &mut Vec<u8>,
) {
    let n = range.end - range.start;
    let mut rel = 0usize;
    while rel < n {
        let plan = plan_prefixed_tile(out.row_offsets, cp.len(), rel, no_empty);
        let rel_end = plan.rel_end_row as usize;
        let tile_body = plan.body_bytes as usize;
        let midpoint = plan.midpoint.map(|(r, b)| (r as usize, b as usize));
        if rel_end == rel + 1 {
            let row_start = out.row_offsets[rel] as usize;
            let row_end = out.row_offsets[rel_end] as usize;
            if row_end > row_start {
                out.output[row_start..row_start + cp.len()].copy_from_slice(cp);
                if tile_body > 0 {
                    let dst_end = out.output.len().min(row_end + SIMD_SLOP);
                    decode_symbol_2h_or_span(
                        simd,
                        table,
                        sym_view,
                        (range.start + rel)..(range.start + rel_end),
                        &mut out.output[row_start + cp.len()..dst_end],
                        None,
                    );
                }
            }
        } else {
            if tile_body > 0 {
                let need = tile_body + SIMD_SLOP;
                if body_scratch.len() < need {
                    body_scratch.resize(need, 0);
                }
                decode_symbol_2h_or_span(
                    simd,
                    table,
                    sym_view,
                    (range.start + rel)..(range.start + rel_end),
                    &mut body_scratch[..need],
                    midpoint,
                );
            }
            scatter_prefixed_tile(
                simd,
                cp,
                body_scratch,
                out.output,
                &out.row_offsets[rel..=rel_end],
            );
        }
        rel = rel_end;
    }
}

#[inline]
pub(super) fn decode_direct_symbol_prefixed<S: Simd>(
    simd: S,
    (table, sym_view): (&SymbolTable, SymbolPayloadView<'_>),
    (cp, no_empty): (&[u8], bool),
    range: Range<usize>,
    out: RangeOut<'_>,
    body_scratch: &mut Vec<u8>,
) {
    let n = range.end - range.start;
    if n == 0 {
        return;
    }
    let total_out = out.row_offsets[n] as usize;
    let use_tiled = !table.has_long_prefixes()
        && n >= 2
        && total_out <= n.saturating_mul(cp.len() + PREFIXED_TILED_AVG_BODY_MAX);
    if use_tiled {
        decode_direct_symbol_prefixed_tiled(
            simd,
            (table, sym_view),
            (cp, no_empty),
            range,
            out,
            body_scratch,
        );
        return;
    }
    let mut cur_row = range.start;
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    table.decode_prefixed_direct_simd(
        simd,
        (sym_view.stream, cp),
        (out.output, out.row_offsets),
        |tok_offs| {
            if cur_row >= range.end {
                return 0;
            }
            let g = cur_row >> 6;
            let lane = cur_row & 63;
            let glen = sym_view.unpack_group_tok_offsets(g, &mut raw_offs);
            let take = (glen - lane).min(range.end - cur_row);
            tok_offs[..=take].copy_from_slice(&raw_offs[lane..=lane + take]);
            cur_row += take;
            take
        },
    );
}

#[derive(Clone, Copy)]
pub(super) struct Delta16SymSrc<'a> {
    pub(super) table: &'a SymbolTable,
    pub(super) sym_view: SymbolPayloadView<'a>,
    pub(super) row_lens: IndexedPackedU32<'a>,
    pub(super) plens: IndexedPackedU32<'a>,
}

#[inline(never)]
pub(super) fn decode_delta16_symbol_range(
    src: Delta16SymSrc<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let mut chain = Delta16Chain::new(cp, out);
        if range.end - range.start < PACKED_GROUP_SIZE {
            decode_delta16_symbol_lanes(simd, src, range, &mut chain);
            return chain.written_u32();
        }
        // Peel any unaligned leading partial 16-row group (<= 15 rows) via the backward-skip
        // lane path so every subsequent tile begins on a `DELTA16_GROUP_SIZE` leader boundary.
        let aligned_start = range.start.next_multiple_of(DELTA16_GROUP_SIZE).min(range.end);
        if aligned_start > range.start {
            decode_delta16_symbol_lanes(simd, src, range.start..aligned_start, &mut chain);
        }
        decode_delta16_symbol_tiles(simd, src, aligned_start..range.end, &mut chain);
        chain.written_u32()
    })
}

#[inline]
fn decode_delta16_symbol_tiles<S: Simd>(
    simd: S,
    src: Delta16SymSrc<'_>,
    range: Range<usize>,
    chain: &mut Delta16Chain<'_>,
) {
    let cp_len: u32 = narrow(chain.cp.len());
    let mut tile_rlens = Vec::new();
    let mut tile_plens = Vec::new();
    let mut suf_scratch = Vec::new();
    let mut row = range.start;
    while row < range.end {
        if range.end - row < PACKED_GROUP_SIZE {
            decode_delta16_symbol_lanes(simd, src, row..range.end, chain);
            break;
        }
        let (next_row, tile_suf) = unpack_delta16_tile_meta(
            src.row_lens,
            src.plens,
            cp_len,
            row..range.end,
            &mut tile_rlens,
            &mut tile_plens,
        );
        let need = tile_suf + SIMD_SLOP;
        if suf_scratch.len() < need {
            suf_scratch.resize(need, 0);
        }
        decode_delta16_symbol_tile(
            simd,
            src.table,
            src.sym_view,
            row..next_row,
            (&tile_rlens, &tile_plens, cp_len),
            &mut suf_scratch[..tile_suf + SIMD_SLOP],
        );
        let suf_buf = if tile_suf > 0 {
            &suf_scratch[..tile_suf + SIMD_SLOP]
        } else {
            &[]
        };
        chain.assemble_tile(simd, row, (&tile_rlens, &tile_plens), (suf_buf, tile_suf));
        row = next_row;
    }
}

#[inline(never)]
pub(super) fn decode_delta16_symbol_lanes<S: Simd>(
    simd: S,
    src: Delta16SymSrc<'_>,
    range: Range<usize>,
    chain: &mut Delta16Chain<'_>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut row = range.start;
            let mut gbuf = GroupLens::new();
            let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
            while row < range.end {
                let g = row >> 6;
                let lane = row & 63;
                let glen = gbuf.unpack(g, src.row_lens, Some(src.plens));
                let _ = src.sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                let take = (glen - lane).min(range.end - row);
                for idx in lane..lane + take {
                    chain.push_lane(
                        &gbuf,
                        idx,
                        |k, dst| {
                            let _ = src.table.decode_prefix_exact(
                                src.sym_view.stream,
                                tok_offs[k]..tok_offs[k + 1],
                                dst,
                            );
                        },
                        |_res_len, dst| {
                            src.table.decode_row_tokens_simd(
                                simd,
                                src.sym_view.stream,
                                tok_offs[idx]..tok_offs[idx + 1],
                                dst,
                            );
                        },
                    );
                }
                row += take;
            }
        },
    );
}

// ================================================================================================
// Radix range SIMD decoders (`Direct` and `Delta16`)
// ================================================================================================

#[inline(never)]
pub(super) fn decode_direct_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        if ctx.exceptions.is_none()
            && matches!(ctx.validity, PageValidity::AllValid)
            && let Some(const_len) = row_lens.constant_value()
        {
            return decode_direct_radix_const_len(simd, &regs, ctx, const_len, range, out);
        }
        let mut rbuf = RadixGroupBuf::new();
        decode_direct_radix_general_tile(simd, &regs, ctx, (row_lens, &mut rbuf, range), out)
    })
}

/// Monomorphized per-mode SIMD kernel for a `(RadixRegs, ParsedRadixMeta)` pair, replacing
/// repeated 4-arm matches across const-len, general, Delta16, and single-row Radix decoders.
trait RadixSimdKernel: Copy {
    fn decode_simd(self, packed: &[u8], packed_len: usize, res_len: usize, dst: &mut [u8]);
}

#[derive(Clone, Copy)]
struct Nibble16Kernel<S: Simd> {
    simd: S,
    nibble: NibbleSimdRegisters<S>,
}

impl<S: Simd> RadixSimdKernel for Nibble16Kernel<S> {
    #[inline(always)]
    fn decode_simd(self, packed: &[u8], _packed_len: usize, res_len: usize, dst: &mut [u8]) {
        decode_nibble16_simd(self.simd, packed, res_len, self.nibble, dst);
    }
}

#[derive(Clone, Copy)]
struct Radix64Kernel<'a, S: Simd> {
    r64: Radix64SimdRegisters<S>,
    alphabet: &'a crate::codecs::radix::Alphabet64,
}

impl<S: Simd> RadixSimdKernel for Radix64Kernel<'_, S> {
    #[inline(always)]
    fn decode_simd(self, packed: &[u8], packed_len: usize, res_len: usize, dst: &mut [u8]) {
        decode_radix64_simd(packed, 0..packed_len, res_len, self.r64, self.alphabet, dst);
    }
}

#[derive(Clone, Copy)]
struct SkelFastKernel<'a, S: Simd> {
    simd: S,
    nibble: NibbleSimdRegisters<S>,
    skel: SkeletonSimdRegisters<S>,
    skeleton: &'a crate::codecs::radix::SkeletonTemplate,
}

impl<S: Simd> RadixSimdKernel for SkelFastKernel<'_, S> {
    #[inline(always)]
    fn decode_simd(self, packed: &[u8], _packed_len: usize, _res_len: usize, dst: &mut [u8]) {
        self.skeleton
            .decode_fast_simd(self.simd, packed, self.nibble, self.skel, dst);
    }
}

#[derive(Clone, Copy)]
struct SkelGeneralKernel<'a, S: Simd> {
    simd: S,
    nibble: NibbleSimdRegisters<S>,
    skeleton: &'a crate::codecs::radix::SkeletonTemplate,
}

impl<S: Simd> RadixSimdKernel for SkelGeneralKernel<'_, S> {
    #[inline(always)]
    fn decode_simd(self, packed: &[u8], _packed_len: usize, _res_len: usize, dst: &mut [u8]) {
        self.skeleton
            .decode_simd(self.simd, packed, self.nibble, dst);
    }
}

trait RadixKernelVisitor<R> {
    fn visit<K: RadixSimdKernel>(self, kernel: K) -> R;
}

impl<S: Simd> RadixRegs<S> {
    #[inline(always)]
    fn visit_kernel<R>(
        &self,
        simd: S,
        meta: &ParsedRadixMeta,
        visitor: impl RadixKernelVisitor<R>,
    ) -> R {
        match (self, meta) {
            (&Self::Nibble16(nibble), _) => visitor.visit(Nibble16Kernel { simd, nibble }),
            (&Self::Radix64(r64), ParsedRadixMeta::Radix64 { alphabet }) => {
                visitor.visit(Radix64Kernel { r64, alphabet })
            }
            (
                &Self::SkeletonNibble16Fast { nibble, skel },
                ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
            ) => visitor.visit(SkelFastKernel {
                simd,
                nibble,
                skel,
                skeleton,
            }),
            (
                &Self::SkeletonNibble16General(nibble),
                ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
            ) => visitor.visit(SkelGeneralKernel {
                simd,
                nibble,
                skeleton,
            }),
            _ => unreachable!("RadixRegs::load always matches ctx.meta"),
        }
    }
}

#[inline(never)]
pub(super) fn decode_direct_radix_const_len<S: Simd>(
    simd: S,
    regs: &RadixRegs<S>,
    ctx: RadixGroupCtx<'_>,
    const_len: u32,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    assert!(
        ctx.exceptions.is_none(),
        "decode_direct_radix_const_len requires an exception-free page"
    );
    let total_rows = range.end - range.start;
    if total_rows == 0 {
        return 0;
    }
    let rlen = const_len as usize;
    if rlen == 0 {
        out.row_offsets[1..=total_rows].fill(0);
        return 0;
    }
    let total_bytes = total_rows
        .checked_mul(rlen)
        .expect("validated page decoded bytes fit in usize");
    assert!(
        total_bytes <= out.output.len(),
        "output buffer must hold decoded range"
    );
    let _ = u32::try_from(total_bytes).expect("validated page decoded bytes fit in u32");
    let res_len = const_len.saturating_sub(ctx.cp_len()) as usize;
    if res_len == 0 {
        let mut write_off = 0usize;
        let mut write_off_u32 = 0u32;
        for off_slot in &mut out.row_offsets[1..=total_rows] {
            out.output[write_off..write_off + rlen].copy_from_slice(ctx.cp);
            write_off += rlen;
            write_off_u32 += const_len;
            *off_slot = write_off_u32;
        }
        return write_off_u32;
    }
    let step = ctx.meta.packed_len_for_clean_row(res_len);
    if ctx.cp.is_empty() {
        decode_direct_radix_const_len_inner::<S, false>(
            simd,
            regs,
            ctx,
            (const_len, res_len, step),
            range,
            out,
        )
    } else {
        decode_direct_radix_const_len_inner::<S, true>(
            simd,
            regs,
            ctx,
            (const_len, res_len, step),
            range,
            out,
        )
    }
}

#[inline(never)]
fn decode_direct_radix_const_len_inner<S: Simd, const HAS_PREFIX: bool>(
    simd: S,
    regs: &RadixRegs<S>,
    ctx: RadixGroupCtx<'_>,
    dims: (u32, usize, usize),
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    struct Visitor<'a, S: Simd, const HAS_PREFIX: bool> {
        simd: S,
        ctx: RadixGroupCtx<'a>,
        dims: (u32, usize, usize),
        range: Range<usize>,
        out: RangeOut<'a>,
    }
    impl<S: Simd, const HAS_PREFIX: bool> RadixKernelVisitor<u32> for Visitor<'_, S, HAS_PREFIX> {
        #[inline(always)]
        fn visit<K: RadixSimdKernel>(self, kernel: K) -> u32 {
            let (_, res_len, step) = self.dims;
            decode_direct_radix_const_len_with::<S, HAS_PREFIX>(
                self.simd,
                self.ctx,
                self.dims,
                self.range,
                self.out,
                #[inline(always)]
                |packed, dst| kernel.decode_simd(packed, step, res_len, dst),
            )
        }
    }
    simd.vectorize(
        #[inline(always)]
        || {
            regs.visit_kernel(
                simd,
                ctx.meta,
                Visitor::<S, HAS_PREFIX> {
                    simd,
                    ctx,
                    dims,
                    range,
                    out,
                },
            )
        },
    )
}

#[inline(always)]
fn decode_const_len_tail_rows<S: Simd, const HAS_PREFIX: bool>(
    (simd, cp_vec): (S, PreloadedPrefix<S>),
    ctx: RadixGroupCtx<'_>,
    (const_len, res_len, step): (u32, usize, usize),
    (mut packed_byte_off, mut write_off, mut write_off_u32): (usize, usize, u32),
    (output, row_offs_chunk): (&mut [u8], &mut [u32]),
    decode_simd_row: &mut impl FnMut(&[u8], &mut [u8]),
) -> (usize, u32) {
    let rlen = const_len as usize;
    let pref = ctx.cp;
    let cp_len = if HAS_PREFIX { pref.len() } else { 0 };
    let payload = ctx.radix_view.payload;
    for off_slot in row_offs_chunk {
        if HAS_PREFIX {
            cp_vec.write(simd, pref, output, write_off);
        }
        let dst = &mut output[write_off + cp_len..];
        if res_len + SIMD_SLOP <= dst.len() {
            if packed_byte_off + SIMD_SLOP <= payload.len() {
                decode_simd_row(&payload[packed_byte_off..], dst);
            } else {
                // `packed_byte_off + step <= payload.len() < packed_byte_off + SIMD_SLOP` guarantees
                // `step < 64`, so a 96 B zero-padded stack copy gives >= 32 B SIMD load headroom.
                debug_assert!(
                    step < SIMD_SLOP,
                    "hot tail copy requires step < SIMD_SLOP (64 B) for 96 B stack buffer"
                );
                let padded =
                    padded_tail_copy::<96>(&payload[packed_byte_off..packed_byte_off + step]);
                decode_simd_row(&padded, dst);
            }
        } else {
            decode_radix_row_scalar(
                ctx.meta,
                &payload[packed_byte_off..packed_byte_off + step],
                &mut dst[..res_len],
            );
        }
        packed_byte_off += step;
        write_off += rlen;
        write_off_u32 += const_len;
        *off_slot = write_off_u32;
    }
    (write_off, write_off_u32)
}

#[inline(always)]
fn decode_direct_radix_const_len_with<S: Simd, const HAS_PREFIX: bool>(
    simd: S,
    ctx: RadixGroupCtx<'_>,
    (const_len, res_len, step): (u32, usize, usize),
    range: Range<usize>,
    out: RangeOut<'_>,
    mut decode_simd_row: impl FnMut(&[u8], &mut [u8]),
) -> u32 {
    let rlen = const_len as usize;
    let pref = ctx.cp;
    let cp_len = if HAS_PREFIX { pref.len() } else { 0 };
    let cp_vec = if HAS_PREFIX {
        PreloadedPrefix::new(simd, pref)
    } else {
        PreloadedPrefix::None
    };
    let payload = ctx.radix_view.payload;
    let out_len = out.output.len();
    let (mut write_off, mut write_off_u32, mut out_row, mut row) =
        (0usize, 0u32, 0usize, range.start);
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let take = (PACKED_GROUP_SIZE - lane).min(range.end - row);
        let mut packed_byte_off = ctx.radix_view.group_packed_offset(g) + lane * step;
        let last_packed_byte_off = packed_byte_off + (take - 1) * step;
        let last_dst_start = write_off + (take - 1) * rlen + cp_len;
        let row_offs_chunk = &mut out.row_offsets[out_row + 1..out_row + 1 + take];
        if last_packed_byte_off + SIMD_SLOP <= payload.len()
            && last_dst_start + res_len + SIMD_SLOP <= out_len
        {
            for off_slot in row_offs_chunk {
                if HAS_PREFIX {
                    cp_vec.write(simd, pref, out.output, write_off);
                }
                decode_simd_row(
                    &payload[packed_byte_off..],
                    &mut out.output[write_off + cp_len..],
                );
                packed_byte_off += step;
                write_off += rlen;
                write_off_u32 += const_len;
                *off_slot = write_off_u32;
            }
        } else {
            (write_off, write_off_u32) = decode_const_len_tail_rows::<S, HAS_PREFIX>(
                (simd, cp_vec),
                ctx,
                (const_len, res_len, step),
                (packed_byte_off, write_off, write_off_u32),
                (out.output, row_offs_chunk),
                &mut decode_simd_row,
            );
        }
        out_row += take;
        row += take;
    }
    write_off_u32
}

#[inline(never)]
pub(super) fn decode_delta16_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut rbuf = RadixGroupBuf::new();
        decode_delta16_radix_tile(simd, &regs, ctx, (row_lens, plens, &mut rbuf, range), out)
    })
}

#[inline(never)]
pub(super) fn decode_delta16_radix_tile<S: Simd>(
    simd: S,
    regs: &RadixRegs<S>,
    ctx: RadixGroupCtx<'_>,
    args: (
        IndexedPackedU32<'_>,
        IndexedPackedU32<'_>,
        &mut RadixGroupBuf,
        Range<usize>,
    ),
    out: RangeOut<'_>,
) -> u32 {
    struct Visitor<'a> {
        ctx: RadixGroupCtx<'a>,
        args: (
            IndexedPackedU32<'a>,
            IndexedPackedU32<'a>,
            &'a mut RadixGroupBuf,
            Range<usize>,
        ),
        out: RangeOut<'a>,
    }
    impl RadixKernelVisitor<u32> for Visitor<'_> {
        #[inline(always)]
        fn visit<K: RadixSimdKernel>(self, kernel: K) -> u32 {
            let ctx = self.ctx;
            decode_delta16_radix_tile_with(ctx, self.args, self.out, |row, target| {
                decode_radix_row_with(ctx, row, target, |packed, packed_len, res_len, dst| {
                    kernel.decode_simd(packed, packed_len, res_len, dst);
                });
            })
        }
    }
    simd.vectorize(
        #[inline(always)]
        || regs.visit_kernel(simd, ctx.meta, Visitor { ctx, args, out }),
    )
}

#[inline(always)]
fn decode_delta16_radix_tile_with(
    ctx: RadixGroupCtx<'_>,
    (row_lens, plens, rbuf, range): (
        IndexedPackedU32<'_>,
        IndexedPackedU32<'_>,
        &mut RadixGroupBuf,
        Range<usize>,
    ),
    out: RangeOut<'_>,
    mut decode_row: impl FnMut(RadixRow, &mut [u8]),
) -> u32 {
    let mut chain = Delta16Chain::new(ctx.cp, out);
    let mut row = range.start;
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = rbuf.unpack(ctx, g, row_lens, Some(plens));
        let base = g * PACKED_GROUP_SIZE;
        let take = (glen - lane).min(range.end - row);
        for idx in lane..lane + take {
            chain.push_lane(
                &rbuf.lens,
                idx,
                |k, dst| ctx.decode_row_prefix(base + k, rbuf.spans[k], dst),
                |res_len, dst| {
                    decode_row(
                        RadixRow {
                            id: narrow(base + idx),
                            span: rbuf.spans[idx],
                            res_len: narrow(res_len),
                        },
                        dst,
                    );
                },
            );
        }
        row += take;
    }
    chain.written_u32()
}

// ================================================================================================
// Shared tiled 2-half `Symbol` and SIMD `Radix` decode helpers (shared with `page::filter`)
// ================================================================================================

/// Minimum decoded suffix bytes to amortize 2-half SIMD dispatch (`decode_two_half`):
/// `2 * 256 B` guarantees each half enters the 128B fast-quad window loop for multiple iterations
/// even on 16-byte phrases.
pub(in crate::page) const SYMBOL_2H_MIN_BYTES: usize = 512;
/// Target per-tile scratch byte cap for L1D-resident 2-half symbol suffix/body decoding
/// (`Delta16 + Symbol` decode/filter and `Direct + Symbol` body-tiled filter).
///
/// Derived from L1D cache geometry: on Graviton4 (`neoverse-v2`, 64 KiB L1D), `24 KiB` scratch
/// sits comfortably inside L1D alongside the hot `SymbolTable` (`4.25 KiB` `U8` or hot `U12`
/// working set) plus tile metadata (`<= 16 KiB`), and minimizes spillover on 32–48 KiB x86 L1D,
/// while still spanning hundreds of rows (`>> SYMBOL_2H_MIN_BYTES = 512 B`) to amortize 2-half
/// SIMD dispatch.
pub(in crate::page) const SYMBOL_SCRATCH_TILE_BYTES_MAX: usize = 24 * 1024;
/// Maximum rows unpacked into a single `Delta16 + Symbol` tile (`2048 * 8 B = 16 KiB` for
/// `tile_rlens` + `tile_plens`, keeping metadata + `24 KiB` suffix scratch `<= 40 KiB` inside
/// 64 KiB L1D even on 1-byte-suffix `Delta16` pages).
const DELTA16_TILE_ROWS_MAX: usize = 2048;

const _: () = assert!(SYMBOL_SCRATCH_TILE_BYTES_MAX >= SYMBOL_2H_MIN_BYTES * 4);
const _: () = assert!(DELTA16_TILE_ROWS_MAX.is_multiple_of(PACKED_GROUP_SIZE));

#[inline(never)]
pub(in crate::page) fn decode_symbol_2h_or_span<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    rows: Range<usize>,
    dst: &mut [u8],
    midpoint: Option<(usize, usize)>,
) {
    if dst.is_empty() {
        return;
    }
    let tok_start = sym_view.tok_offset_at(rows.start);
    let tok_end = sym_view.tok_offset_at(rows.end);
    if dst.len() >= SYMBOL_2H_MIN_BYTES
        && let Some((mid_row, mid_byte)) = midpoint
    {
        let tok_mid = sym_view.tok_offset_at(rows.start + mid_row);
        assert!(
            tok_start <= tok_mid && tok_mid <= tok_end && mid_byte <= dst.len(),
            "decode_symbol_2h_or_span requires monotonic token/byte midpoint within span"
        );
        let (s0, s1) = dst.split_at_mut(mid_byte);
        let halves = [(tok_start..tok_mid, s0), (tok_mid..tok_end, s1)];
        if table.has_long_prefixes() {
            table.decode_two_half_long_prefix(simd, sym_view.stream, halves);
        } else {
            table.decode_two_half(simd, sym_view.stream, halves);
        }
    } else if table.has_long_prefixes() {
        table.decode_tokens_long_prefix_simd(simd, sym_view.stream, tok_start..tok_end, dst);
    } else {
        table.decode_tokens_simd(simd, sym_view.stream, tok_start..tok_end, dst);
    }
}

/// Decode one `Delta16 + Symbol` tile's suffixes (`rows`) into `dst` using 2-half SIMD when
/// the tile spans at least one full 64-row group.
#[inline(never)]
pub(in crate::page) fn decode_delta16_symbol_tile<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    rows: Range<usize>,
    (tile_rlens, tile_plens, cp_len): (&[u32], &[u32], u32),
    dst: &mut [u8],
) {
    let n = rows.end - rows.start;
    assert_eq!(tile_rlens.len(), n, "tile_rlens must match tile row count");
    assert_eq!(tile_plens.len(), n, "tile_plens must match tile row count");
    let midpoint = (dst.len() >= SYMBOL_2H_MIN_BYTES && n >= PACKED_GROUP_SIZE)
        .then(|| {
            let mid_row = (n / 2) & !(DELTA16_GROUP_SIZE - 1);
            let mid_byte =
                delta16_slice_suffix_bytes(&tile_rlens[..mid_row], &tile_plens[..mid_row], cp_len);
            (mid_byte >= 128 && dst.len() - mid_byte >= 128).then_some((mid_row, mid_byte))
        })
        .flatten();
    decode_symbol_2h_or_span(simd, table, sym_view, rows, dst, midpoint);
}

/// Unpack `row_lens` and `plens` for one L2-bounded tile starting at `rows.start` (aligned to
/// `DELTA16_GROUP_SIZE`), returning `(next_row, total_suffix_bytes)`.
pub(in crate::page) fn unpack_delta16_tile_meta(
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp_len: u32,
    rows: Range<usize>,
    tile_rlens: &mut Vec<u32>,
    tile_plens: &mut Vec<u32>,
) -> (usize, usize) {
    tile_rlens.clear();
    tile_plens.clear();
    let mut gbuf = GroupLens::new();
    let mut cur = rows.start;
    let mut tile_suf = 0usize;
    while cur < rows.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = gbuf.unpack(g, row_lens, Some(plens));
        let take = (glen - lane).min(rows.end - cur);
        let rslice = &gbuf.rlens[lane..lane + take];
        let pslice = &gbuf.plens[lane..lane + take];
        tile_rlens.extend_from_slice(rslice);
        tile_plens.extend_from_slice(pslice);
        tile_suf += delta16_slice_suffix_bytes(rslice, pslice, cp_len);
        cur += take;
        let at_cap = tile_rlens.len() >= DELTA16_TILE_ROWS_MAX
            || (tile_rlens.len() >= PACKED_GROUP_SIZE && tile_suf >= SYMBOL_SCRATCH_TILE_BYTES_MAX);
        if at_cap && rows.end - cur >= PACKED_GROUP_SIZE {
            break;
        }
    }
    (cur, tile_suf)
}

#[inline]
pub(in crate::page) fn delta16_slice_suffix_bytes(
    rlens: &[u32],
    plens: &[u32],
    cp_len: u32,
) -> usize {
    rlens
        .iter()
        .zip(plens)
        .map(|(&rl, &pl)| RawPayloadView::row_res_len(rl, cp_len, pl))
        .sum()
}

#[derive(Clone, Copy)]
pub(in crate::page) struct RadixRow {
    pub(in crate::page) id: u32,
    pub(in crate::page) span: (u32, u32),
    pub(in crate::page) res_len: u32,
}

pub(in crate::page) enum RadixRegs<S: Simd> {
    Nibble16(NibbleSimdRegisters<S>),
    SkeletonNibble16Fast {
        nibble: NibbleSimdRegisters<S>,
        skel: SkeletonSimdRegisters<S>,
    },
    SkeletonNibble16General(NibbleSimdRegisters<S>),
    Radix64(Radix64SimdRegisters<S>),
}

impl<S: Simd> RadixRegs<S> {
    #[inline(always)]
    pub(in crate::page) fn load(simd: S, meta: &ParsedRadixMeta) -> Self {
        match meta {
            ParsedRadixMeta::Nibble16 { alphabet } => {
                Self::Nibble16(NibbleSimdRegisters::load(simd, alphabet))
            }
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                let nibble = NibbleSimdRegisters::load(simd, alphabet);
                let skel = SkeletonSimdRegisters::load(simd, skeleton);
                if skel.uses_fast_path() {
                    Self::SkeletonNibble16Fast { nibble, skel }
                } else {
                    Self::SkeletonNibble16General(nibble)
                }
            }
            ParsedRadixMeta::Radix64 { alphabet } => {
                Self::Radix64(Radix64SimdRegisters::load(simd, alphabet))
            }
        }
    }

    #[inline(always)]
    pub(in crate::page) fn decode_row(
        &self,
        simd: S,
        ctx: RadixGroupCtx<'_>,
        row: RadixRow,
        target: &mut [u8],
    ) {
        struct Visitor<'a> {
            ctx: RadixGroupCtx<'a>,
            row: RadixRow,
            target: &'a mut [u8],
        }
        impl RadixKernelVisitor<()> for Visitor<'_> {
            #[inline(always)]
            fn visit<K: RadixSimdKernel>(self, kernel: K) {
                decode_radix_row_with(self.ctx, self.row, self.target, |p, plen, rlen, dst| {
                    kernel.decode_simd(p, plen, rlen, dst);
                });
            }
        }
        self.visit_kernel(simd, ctx.meta, Visitor { ctx, row, target });
    }
}

#[inline(always)]
fn decode_radix_row_with(
    ctx: RadixGroupCtx<'_>,
    row: RadixRow,
    target: &mut [u8],
    simd_decode: impl FnOnce(&[u8], usize, usize, &mut [u8]),
) {
    let (pstart, pend) = (row.span.0 as usize, row.span.1 as usize);
    let res_len = row.res_len as usize;
    if pstart == pend {
        if let Some(raw_exc) = ctx.exceptions.and_then(|e| e.get(row.id)) {
            target[..raw_exc.len()].copy_from_slice(raw_exc);
        }
        return;
    }
    let payload = ctx.radix_view.payload;
    let packed_len = pend - pstart;
    if res_len + SIMD_SLOP <= target.len() {
        if pstart + SIMD_SLOP <= payload.len() {
            simd_decode(&payload[pstart..], packed_len, res_len, target);
        } else {
            // `pend <= payload.len() < pstart + SIMD_SLOP`, so `packed_len < 64` and a 96-byte
            // zero-padded stack copy gives >= 33 B of tail headroom for SIMD loads on tiny pages
            // and the final rows of any Radix page.
            let padded = padded_tail_copy::<96>(&payload[pstart..pend]);
            simd_decode(&padded, packed_len, res_len, target);
        }
    } else {
        decode_radix_row_scalar(ctx.meta, &payload[pstart..pend], &mut target[..res_len]);
    }
}

#[inline]
pub(super) fn decode_radix_row_scalar(meta: &ParsedRadixMeta, packed: &[u8], target: &mut [u8]) {
    match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => {
            decode_nibble16_scalar(packed, target.len(), alphabet, target);
        }
        ParsedRadixMeta::Radix64 { alphabet } => {
            decode_radix64_scalar(packed, target.len(), alphabet, target);
        }
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton.decode_row_scalar(packed, alphabet, target);
        }
    }
}

#[inline(never)]
pub(super) fn decode_direct_radix_general_tile<S: Simd>(
    simd: S,
    regs: &RadixRegs<S>,
    ctx: RadixGroupCtx<'_>,
    args: (IndexedPackedU32<'_>, &mut RadixGroupBuf, Range<usize>),
    out: RangeOut<'_>,
) -> u32 {
    struct Visitor<'a, S: Simd> {
        simd: S,
        ctx: RadixGroupCtx<'a>,
        args: (IndexedPackedU32<'a>, &'a mut RadixGroupBuf, Range<usize>),
        out: RangeOut<'a>,
    }
    impl<S: Simd> RadixKernelVisitor<u32> for Visitor<'_, S> {
        #[inline(always)]
        fn visit<K: RadixSimdKernel>(self, kernel: K) -> u32 {
            let ctx = self.ctx;
            decode_direct_radix_general_tile_with(
                self.simd,
                ctx,
                self.args,
                self.out,
                |row, target| {
                    decode_radix_row_with(ctx, row, target, |packed, packed_len, res_len, dst| {
                        kernel.decode_simd(packed, packed_len, res_len, dst);
                    });
                },
            )
        }
    }
    simd.vectorize(
        #[inline(always)]
        || {
            regs.visit_kernel(
                simd,
                ctx.meta,
                Visitor {
                    simd,
                    ctx,
                    args,
                    out,
                },
            )
        },
    )
}

#[inline(always)]
fn decode_direct_radix_general_tile_with<S: Simd>(
    simd: S,
    ctx: RadixGroupCtx<'_>,
    (row_lens, rbuf, range): (IndexedPackedU32<'_>, &mut RadixGroupBuf, Range<usize>),
    out: RangeOut<'_>,
    mut decode_row: impl FnMut(RadixRow, &mut [u8]),
) -> u32 {
    let pref = ctx.cp;
    let cp_vec = PreloadedPrefix::new(simd, pref);
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = rbuf.unpack(ctx, g, row_lens, None);
        let take = (glen - lane).min(range.end - row);
        for offset in 0..take {
            let idx = lane + offset;
            let rlen = rbuf.lens.rlens[idx] as usize;
            if rlen > 0 {
                if !pref.is_empty() {
                    cp_vec.write(simd, pref, out.output, write_off);
                }
                let res_len = rbuf.res_lens[idx];
                if res_len > 0 {
                    decode_row(
                        RadixRow {
                            id: narrow(row + offset),
                            span: rbuf.spans[idx],
                            res_len,
                        },
                        &mut out.output[write_off + pref.len()..],
                    );
                }
                write_off += rlen;
            }
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}
