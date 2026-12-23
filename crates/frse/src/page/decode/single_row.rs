use std::ops::ControlFlow;

use fearless_simd::{Simd, dispatch};

use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_simd,
    decode_radix64_simd,
};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::errors::FrseError;
use crate::page::layout::{ResidualLayout, SectionSpan};
use crate::page::repr::{
    FramedPage, GroupLens, PageValidity, ParsedRadixMeta, RadixGroupBuf, RadixGroupCtx,
    RawPayloadView, delta16_backward_walk,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::slop::{SIMD_SLOP, padded_tail_copy, simd_level};
use crate::util::wire::PACKED_GROUP_SIZE;

/// Bitmasks selecting the `len` inline payload bytes (bits `32..32 + 8 * len`) of a little-endian
/// 16-byte German-string view after shifting a 16-byte load left by 32 bits.
const INLINE_VIEW_MASKS: [u128; 13] = [
    0x0000_0000_0000_0000_0000_0000_0000_0000,
    0x0000_0000_0000_0000_0000_00FF_0000_0000,
    0x0000_0000_0000_0000_0000_FFFF_0000_0000,
    0x0000_0000_0000_0000_00FF_FFFF_0000_0000,
    0x0000_0000_0000_0000_FFFF_FFFF_0000_0000,
    0x0000_0000_0000_00FF_FFFF_FFFF_0000_0000,
    0x0000_0000_0000_FFFF_FFFF_FFFF_0000_0000,
    0x0000_0000_00FF_FFFF_FFFF_FFFF_0000_0000,
    0x0000_0000_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0x0000_00FF_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0x0000_FFFF_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0x00FF_FFFF_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_0000_0000,
];

/// Build an inline (`len <= 12`) 16-byte little-endian German-string view on an unpadded tail.
#[inline(always)]
pub(super) fn make_inline_view_scalar(bytes: &[u8]) -> u128 {
    let len = bytes.len();
    // Debug-only on hot per-row view path; callers guarantee inline length <= 12.
    debug_assert!(len <= 12, "inline German-string view requires len <= 12");
    if len == 0 {
        return 0u128;
    }
    let mut tmp = [0u8; 16];
    tmp[4..4 + len].copy_from_slice(bytes);
    u128::from_le_bytes(tmp) | u128::from(narrow::<u32, _>(len))
}

/// Build an inline (`len <= 12`) 16-byte little-endian German-string view from `buf[start..start +
/// len]` without branches on `len` or `memcpy` whenever `buf` has `>= 16 B` available from `start`
/// (always true on `SIMD_SLOP`-padded decode buffers), falling back cleanly on an unpadded tail.
#[inline(always)]
pub(super) fn make_inline_view_padded(buf: &[u8], start: usize, len: usize) -> u128 {
    if let Some(chunk16) = buf.get(start..).and_then(|s| s.first_chunk::<16>()) {
        let word = u128::from_le_bytes(*chunk16);
        u128::from(narrow::<u32, _>(len)) | ((word << 32) & INLINE_VIEW_MASKS[len])
    } else {
        make_inline_view_scalar(&buf[start..start + len])
    }
}

#[inline(always)]
pub(super) fn make_german_view_padded(
    buf: &[u8],
    start: usize,
    len: usize,
    buffer_id: u32,
    offset: u32,
) -> (u128, bool) {
    if len <= 12 {
        (make_inline_view_padded(buf, start, len), false)
    } else {
        let len_u32: u32 = narrow(len);
        let prefix = u32::from_le_bytes(
            *buf[start..]
                .first_chunk::<4>()
                .expect("outlined German-string row has len > 12 >= 4"),
        );
        let view = u128::from(len_u32)
            | (u128::from(prefix) << 32)
            | (u128::from(buffer_id) << 64)
            | (u128::from(offset) << 96);
        (view, true)
    }
}

// ================================================================================================
// Shared single-row (`O(|row_i|)`) & gather row-from-group reconstruction
// ================================================================================================

/// Reconstruct one non-empty framed row into `target` from an already-unpacked 64-row group,
/// handling constant prefixes and `O(|row_i|)` `Delta16` backward-skip prefix chaining.
#[inline]
pub(super) fn decode_framed_row_from_group(
    pref: &[u8],
    gbuf: &GroupLens,
    lane: usize,
    target: &mut [u8],
    mut fill_prefix: impl FnMut(usize, &mut [u8]),
    fill_suffix: impl FnOnce(&mut [u8]),
) {
    if !pref.is_empty() {
        target[..pref.len()].copy_from_slice(pref);
    }
    let body = &mut target[pref.len()..];
    if body.is_empty() {
        return;
    }
    let plen = gbuf.plens[lane] as usize;
    if plen > 0 {
        let _ = delta16_backward_walk(
            &gbuf.rlens,
            &gbuf.plens,
            narrow(pref.len()),
            lane,
            plen,
            |k, pk, needed| {
                fill_prefix(k, &mut body[pk..needed]);
                ControlFlow::Continue(())
            },
        );
    }
    if body.len() > plen {
        fill_suffix(&mut body[plen..]);
    }
}

/// Sink for single-pass `indices_views` gather over a `Framed` page, decoding each valid selected
/// row directly into `output` (or an L1-hot stack buffer when all selected rows are inline) and
/// emitting its 16-byte German-string view immediately while bytes are cache-hot.
pub(super) struct GatherViewsSink<'a> {
    pub(super) validity: PageValidity<'a>,
    pub(super) lens: IndexedPackedU32<'a>,
    pub(super) row_ids: &'a [u32],
    pub(super) buffer_id: u32,
    pub(super) base_offset: u32,
    pub(super) output: Option<&'a mut [u8]>,
    pub(super) out_views: &'a mut Vec<u128>,
}

/// 64-row group-cached length lookup over `IndexedPackedU32`, honoring constant-length pages.
pub(super) struct GroupCachedLens<'a> {
    lens: IndexedPackedU32<'a>,
    const_len: Option<u32>,
    cached_group: usize,
    buf: [u32; PACKED_GROUP_SIZE],
}

impl<'a> GroupCachedLens<'a> {
    #[inline(always)]
    pub(super) fn new(lens: IndexedPackedU32<'a>) -> Self {
        Self {
            lens,
            const_len: lens.constant_value(),
            cached_group: usize::MAX,
            buf: [0u32; PACKED_GROUP_SIZE],
        }
    }

    #[inline(always)]
    pub(super) fn len_at(&mut self, row_idx: usize) -> usize {
        if let Some(c) = self.const_len {
            return c as usize;
        }
        let g = row_idx >> 6;
        if g != self.cached_group {
            let _ = self.lens.unpack_group(g, &mut self.buf);
            self.cached_group = g;
        }
        self.buf[row_idx & 63] as usize
    }
}

impl GatherViewsSink<'_> {
    #[inline]
    fn for_each(self, decode_row: impl FnMut(usize, &mut [u8])) {
        if let Some(buf) = self.output {
            gather_views_loop::<false>(
                (self.validity, self.lens),
                self.row_ids,
                (self.buffer_id, self.base_offset),
                buf,
                self.out_views,
                decode_row,
            );
        } else {
            let mut inline_scratch = [0u8; 16 + SIMD_SLOP];
            gather_views_loop::<true>(
                (self.validity, self.lens),
                self.row_ids,
                (self.buffer_id, self.base_offset),
                &mut inline_scratch,
                self.out_views,
                decode_row,
            );
        }
    }
}

#[inline(always)]
fn gather_views_loop<const INLINE_ONLY: bool>(
    (validity, lens): (PageValidity<'_>, IndexedPackedU32<'_>),
    row_ids: &[u32],
    (buffer_id, base_offset): (u32, u32),
    buf: &mut [u8],
    out_views: &mut Vec<u128>,
    mut decode_row: impl FnMut(usize, &mut [u8]),
) {
    let mut cached_lens = GroupCachedLens::new(lens);
    let mut write_off = 0usize;
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            out_views.push(0u128);
            continue;
        }
        let rlen = cached_lens.len_at(row_idx);
        if rlen == 0 {
            out_views.push(0u128);
            continue;
        }
        if INLINE_ONLY {
            assert!(rlen <= 12, "inline-only gather row must be <= 12 bytes");
            decode_row(row_idx, &mut buf[..rlen]);
            out_views.push(make_inline_view_padded(buf, 0, rlen));
        } else {
            decode_row(row_idx, &mut buf[write_off..write_off + rlen]);
            let (view, _) = make_german_view_padded(
                buf,
                write_off,
                rlen,
                buffer_id,
                base_offset + narrow::<u32, _>(write_off),
            );
            out_views.push(view);
            write_off += rlen;
        }
    }
}

/// Target rows for the shared group-cached framed row decoder (single-row RA, `indices` gather,
/// or single-pass `indices_views` gather).
pub(super) enum RowTargets<'a> {
    Single {
        row_id: u32,
        target: &'a mut [u8],
    },
    Gather {
        row_ids: &'a [u32],
        offsets: &'a [u32],
        output: &'a mut [u8],
    },
    GatherViews(GatherViewsSink<'a>),
}

impl RowTargets<'_> {
    #[inline]
    pub(super) fn for_each(self, mut f: impl FnMut(usize, &mut [u8])) {
        match self {
            Self::Single { row_id, target } => f(row_id as usize, target),
            Self::Gather {
                row_ids,
                offsets,
                output,
            } => {
                let base = offsets[0] as usize;
                for (idx, &id) in row_ids.iter().enumerate() {
                    let start = offsets[idx] as usize - base;
                    let end = offsets[idx + 1] as usize - base;
                    if start < end {
                        f(id as usize, &mut output[start..end]);
                    }
                }
            }
            Self::GatherViews(sink) => sink.for_each(f),
        }
    }
}

/// Shared 64-row group-cached decoder for both non-fast-path single-row RA and `indices` gather.
pub(super) fn decode_framed_targets(
    fp: FramedPage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    targets: RowTargets<'_>,
) -> Result<(), FrseError> {
    let cp = fp.const_prefix();
    match fp.layout.residuals {
        ResidualLayout::Empty => Ok(()),
        ResidualLayout::Raw { payload } => {
            let raw_view = fp.raw_view(payload)?;
            decode_raw_targets(cp, lens, plens, raw_view, targets);
            Ok(())
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => decode_framed_targets_symbol(fp, lens, plens, (symbol_table, payload), targets),
        ResidualLayout::Radix { .. } => {
            fp.with_radix_ctx(|ctx| decode_radix_targets(ctx, lens, plens, targets))
        }
        ResidualLayout::RowLz { payload } => {
            let lz_view = fp.row_lz_view(payload)?;
            decode_lz_targets(cp, lens, plens, lz_view, targets);
            Ok(())
        }
    }
}

pub(super) fn decode_raw_targets(
    cp: &[u8],
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    raw_view: RawPayloadView<'_>,
    targets: RowTargets<'_>,
) {
    if plens.is_none() && cp.is_empty() {
        targets.for_each(|row_idx, dst| {
            let off = lens.offset_at(row_idx) as usize;
            dst.copy_from_slice(&raw_view.data[off..off + dst.len()]);
        });
        return;
    }
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            let _ = raw_view.unpack_group_offsets(g, lens, plens, &mut gbuf, &mut raw_offs);
            cached_g = g;
        }
        let lane = row_idx & 63;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| d.copy_from_slice(&raw_view.data[raw_offs[k]..raw_offs[k] + d.len()]),
            |d| d.copy_from_slice(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]]),
        );
    });
}

#[inline(always)]
fn gather_clean_radix_loop<S: Simd>(
    simd: S,
    ctx: RadixGroupCtx<'_>,
    (res_len, step): (usize, usize),
    (row_ids, offsets, output): (&[u32], &[u32], &mut [u8]),
    mut decode: impl FnMut(&[u8], &mut [u8]),
) {
    let cp = ctx.cp;
    let cp_len = cp.len();
    let payload = ctx.radix_view.payload;
    simd.vectorize(
        #[inline(always)]
        || {
            for (i, &id) in row_ids.iter().enumerate() {
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                if end <= start {
                    continue;
                }
                if cp_len > 0 {
                    output[start..start + cp_len].copy_from_slice(cp);
                }
                if res_len == 0 {
                    continue;
                }
                let row_idx = id as usize;
                let pstart =
                    ctx.radix_view.group_packed_offset(row_idx >> 6) + (row_idx & 63) * step;
                let dst = &mut output[start + cp_len..];
                if pstart + SIMD_SLOP <= payload.len() {
                    decode(&payload[pstart..], dst);
                } else {
                    let padded = padded_tail_copy::<96>(&payload[pstart..pstart + step]);
                    decode(&padded, dst);
                }
            }
        },
    );
}

#[inline(never)]
fn decode_direct_radix_const_len_gather(
    ctx: RadixGroupCtx<'_>,
    const_len: u32,
    row_ids: &[u32],
    offsets: &[u32],
    output: &mut [u8],
) {
    let res_len = (const_len as usize).saturating_sub(ctx.cp.len());
    let step = ctx.meta.packed_len_for_clean_row(res_len);
    dispatch!(simd_level(), simd => {
        match ctx.meta {
            ParsedRadixMeta::Nibble16 { alphabet } => {
                let nibble = NibbleSimdRegisters::load(simd, alphabet);
                gather_clean_radix_loop(
                    simd,
                    ctx,
                    (res_len, step),
                    (row_ids, offsets, output),
                    |p, d| decode_nibble16_simd(simd, p, res_len, nibble, d),
                );
            }
            ParsedRadixMeta::Radix64 { alphabet } => {
                let r64 = Radix64SimdRegisters::load(simd, alphabet);
                gather_clean_radix_loop(
                    simd,
                    ctx,
                    (res_len, step),
                    (row_ids, offsets, output),
                    |p, d| decode_radix64_simd(p, 0..step, res_len, r64, alphabet, d),
                );
            }
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                let nibble = NibbleSimdRegisters::load(simd, alphabet);
                let skel = SkeletonSimdRegisters::load(simd, skeleton);
                if skel.uses_fast_path() {
                    gather_clean_radix_loop(
                        simd,
                        ctx,
                        (res_len, step),
                        (row_ids, offsets, output),
                        |p, d| skeleton.decode_fast_simd(simd, p, nibble, skel, d),
                    );
                } else {
                    gather_clean_radix_loop(
                        simd,
                        ctx,
                        (res_len, step),
                        (row_ids, offsets, output),
                        |p, d| skeleton.decode_simd(simd, p, nibble, d),
                    );
                }
            }
        }
    });
}

pub(super) fn decode_radix_targets(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    targets: RowTargets<'_>,
) {
    if plens.is_none()
        && ctx.exceptions.is_none()
        && matches!(ctx.validity, PageValidity::AllValid)
        && let Some(const_len) = lens.constant_value()
        && let RowTargets::Gather {
            row_ids,
            offsets,
            output,
        } = targets
    {
        decode_direct_radix_const_len_gather(ctx, const_len, row_ids, offsets, output);
        return;
    }
    let mut cached_g = usize::MAX;
    let mut rbuf = RadixGroupBuf::new();
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            let _ = rbuf.unpack(ctx, g, lens, plens);
            cached_g = g;
        }
        let lane = row_idx & 63;
        let base = g * PACKED_GROUP_SIZE;
        decode_framed_row_from_group(
            ctx.cp,
            &rbuf.lens,
            lane,
            dst,
            |k, d| ctx.decode_row_prefix(base + k, rbuf.spans[k], d),
            |d| ctx.decode_row_prefix(row_idx, rbuf.spans[lane], d),
        );
    });
}

pub(super) fn decode_lz_targets(
    cp: &[u8],
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    lz_view: RowLzPayloadView<'_>,
    targets: RowTargets<'_>,
) {
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            if let Some(p) = plens {
                let _ = gbuf.unpack(g, lens, Some(p));
            }
            cached_g = g;
        }
        let lane = row_idx & 63;
        let base = g * PACKED_GROUP_SIZE;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| {
                let _ = lz_view.decode_row_prefix(base + k, d);
            },
            |d| lz_view.decode_row(row_idx, d),
        );
    });
}

/// Shared `Direct + Symbol` (strict `O(1)` `tok_span_at`) and `Delta16 + Symbol` (group-cached)
/// target decoder used by both [`PageDecoder`] and [`FrsePinnedPage`].
#[inline(always)]
pub(super) fn decode_symbol_targets_with(
    cp: &[u8],
    (lens, plens): (IndexedPackedU32<'_>, Option<IndexedPackedU32<'_>>),
    sym_view: crate::page::repr::SymbolPayloadView<'_>,
    targets: RowTargets<'_>,
    mut decode_prefix: impl FnMut(std::ops::Range<usize>, &mut [u8]),
    mut decode_row: impl FnMut(std::ops::Range<usize>, &mut [u8]),
) {
    if plens.is_none() {
        targets.for_each(|row_idx, dst| {
            if dst.is_empty() {
                return;
            }
            if !cp.is_empty() {
                let take = cp.len().min(dst.len());
                dst[..take].copy_from_slice(&cp[..take]);
                if dst.len() <= cp.len() {
                    return;
                }
            }
            decode_row(sym_view.tok_span_at(row_idx), &mut dst[cp.len()..]);
        });
        return;
    }
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            if let Some(p) = plens {
                let _ = gbuf.unpack(g, lens, Some(p));
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            cached_g = g;
        }
        let lane = row_idx & 63;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| decode_prefix(tok_offs[k]..tok_offs[k + 1], d),
            |d| decode_row(tok_offs[lane]..tok_offs[lane + 1], d),
        );
    });
}

fn decode_framed_targets_symbol(
    fp: FramedPage<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    (symbol_table, payload): (SectionSpan, SectionSpan),
    targets: RowTargets<'_>,
) -> Result<(), FrseError> {
    let cp = fp.const_prefix();
    let sym_view = fp.symbol_view(payload)?;
    fp.with_symbol_table(symbol_table, |table| {
        decode_symbol_targets_with(
            cp,
            (lens, plens),
            sym_view,
            targets,
            |toks, d| {
                let _ = table.decode_prefix_exact(sym_view.stream, toks, d);
            },
            |toks, d| {
                let _ = table.decode_random_access_tokens(sym_view.stream, toks, d);
            },
        );
    });
    Ok(())
}

pub(super) fn decode_framed_valid_row(fp: FramedPage<'_>, row_id: usize, target: &mut [u8]) {
    let row_lens = fp.row_lens().expect("trusted row_lens");
    let plens = fp.delta16_prefix_lens().expect("trusted prefix_lens");
    decode_framed_targets(
        fp,
        row_lens,
        plens,
        RowTargets::Single {
            row_id: narrow(row_id),
            target,
        },
    )
    .expect("trusted framed single-row decode");
}
