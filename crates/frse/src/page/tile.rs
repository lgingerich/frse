//! Shared tiled 4-quarter `Symbol` and SIMD `Radix` decode kernels used by both [`super::decode`]
//! and [`super::filter`].

use std::ops::Range;

use fearless_simd::Simd;

use super::codec::DELTA16_GROUP_SIZE;
use super::repr::{GroupLens, ParsedRadixMeta, RadixGroupCtx, RawPayloadView, SymbolPayloadView};
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
use crate::codecs::symbol::SymbolTable;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

/// Minimum decoded suffix bytes to amortize 4-quarter SIMD dispatch (`decode_four_quarter`).
pub(super) const SYMBOL_4Q_MIN_BYTES: usize = 512;
/// Target per-tile scratch byte cap for tiled 4-quarter symbol suffix decoding (`const_prefix +
/// Direct + Symbol` and `Delta16 + Symbol`): keeps `<= 1 MiB` pages in a single 4-quarter pass
/// while bounding peak scratch memory and keeping `suf_scratch` L2/L3-hot on multi-hundred-MiB
/// pages.
pub(super) const SYMBOL_SCRATCH_TILE_BYTES_MAX: usize = 1024 * 1024;
/// Maximum rows unpacked into a single `Delta16 + Symbol` tile (`16K * 8 B = 128 KiB` for
/// `tile_rlens` + `tile_plens`, keeping metadata L2-hot on 122K-row+ groups while decoding all
/// `<= 16K`-row pages in one pass).
const DELTA16_TILE_ROWS_MAX: usize = 16_384;

#[inline(always)]
pub(super) fn decode_symbol_4q_or_span<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    rows: Range<usize>,
    dst: &mut [u8],
    split_quarters: impl FnOnce(usize) -> Option<([usize; 3], [usize; 3])>,
) {
    if dst.is_empty() {
        return;
    }
    let row_count = rows.end - rows.start;
    let tok_start = sym_view.tok_counts.offset_at(rows.start) as usize;
    let tok_end = sym_view.tok_counts.offset_at(rows.end) as usize;
    if dst.len() >= SYMBOL_4Q_MIN_BYTES
        && let Some(([q1, q2, q3], [s0_len, s1_len, s2_len])) = split_quarters(row_count)
    {
        let t1 = sym_view.tok_counts.offset_at(rows.start + q1) as usize;
        let t2 = sym_view.tok_counts.offset_at(rows.start + q2) as usize;
        let t3 = sym_view.tok_counts.offset_at(rows.start + q3) as usize;
        let (first_half, second_half) = dst.split_at_mut(s0_len + s1_len);
        let (s0, s1) = first_half.split_at_mut(s0_len);
        let (s2, s3) = second_half.split_at_mut(s2_len);
        let quarters = [
            (tok_start..t1, s0),
            (t1..t2, s1),
            (t2..t3, s2),
            (t3..tok_end, s3),
        ];
        if table.has_long_prefixes() {
            table.decode_four_quarter_long_prefix(simd, sym_view.stream, quarters);
        } else {
            table.decode_four_quarter(simd, sym_view.stream, quarters);
        }
    } else if table.has_long_prefixes() {
        table.decode_tokens_long_prefix_simd(simd, sym_view.stream, tok_start..tok_end, dst);
    } else {
        table.decode_tokens_simd(simd, sym_view.stream, tok_start..tok_end, dst);
    }
}

/// Decode one `Delta16 + Symbol` tile's suffixes (`rows`) into `dst` using 4-quarter SIMD when
/// the tile spans at least one full 64-row group.
#[inline(always)]
pub(super) fn decode_delta16_symbol_tile<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    rows: Range<usize>,
    (tile_rlens, tile_plens, cp_len): (&[u32], &[u32], u32),
    dst: &mut [u8],
) {
    decode_symbol_4q_or_span(simd, table, sym_view, rows, dst, |n| {
        (n >= PACKED_GROUP_SIZE).then(|| {
            let q1 = (n / 4) & !(DELTA16_GROUP_SIZE - 1);
            let q2 = (n / 2) & !(DELTA16_GROUP_SIZE - 1);
            let q3 = ((n * 3) / 4) & !(DELTA16_GROUP_SIZE - 1);
            let s0 = delta16_slice_suffix_bytes(&tile_rlens[..q1], &tile_plens[..q1], cp_len);
            let s1 = delta16_slice_suffix_bytes(&tile_rlens[q1..q2], &tile_plens[q1..q2], cp_len);
            let s2 = delta16_slice_suffix_bytes(&tile_rlens[q2..q3], &tile_plens[q2..q3], cp_len);
            ([q1, q2, q3], [s0, s1, s2])
        })
    });
}

/// Unpack `row_lens` and `plens` for one L2-bounded tile starting at `rows.start` (aligned to
/// `DELTA16_GROUP_SIZE`), returning `(next_row, total_suffix_bytes)`.
pub(super) fn unpack_delta16_tile_meta(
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
pub(super) fn delta16_slice_suffix_bytes(rlens: &[u32], plens: &[u32], cp_len: u32) -> usize {
    rlens
        .iter()
        .zip(plens)
        .map(|(&rl, &pl)| RawPayloadView::row_res_len(rl, cp_len, pl))
        .sum()
}

#[derive(Clone, Copy)]
pub(super) struct RadixRow {
    pub(super) id: u32,
    pub(super) span: (u32, u32),
    pub(super) res_len: u32,
}

pub(super) enum RadixRegs<S: Simd> {
    Nibble16(NibbleSimdRegisters<S>),
    SkeletonNibble16 {
        nibble: NibbleSimdRegisters<S>,
        skel: SkeletonSimdRegisters<S>,
    },
    Radix64(Radix64SimdRegisters<S>),
}

impl<S: Simd> RadixRegs<S> {
    pub(super) fn load(simd: S, meta: &ParsedRadixMeta) -> Self {
        match meta {
            ParsedRadixMeta::Nibble16 { alphabet } => {
                Self::Nibble16(NibbleSimdRegisters::load(simd, alphabet))
            }
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => Self::SkeletonNibble16 {
                nibble: NibbleSimdRegisters::load(simd, alphabet),
                skel: SkeletonSimdRegisters::load(simd, skeleton),
            },
            ParsedRadixMeta::Radix64 { alphabet } => {
                Self::Radix64(Radix64SimdRegisters::load(simd, alphabet))
            }
        }
    }

    #[inline(always)]
    pub(super) fn decode_row(
        &self,
        simd: S,
        ctx: RadixGroupCtx<'_>,
        row: RadixRow,
        target: &mut [u8],
    ) {
        let (pstart, pend) = (row.span.0 as usize, row.span.1 as usize);
        let res_len = row.res_len as usize;
        if pstart == pend {
            if let Some(raw_exc) = ctx.exceptions.and_then(|e| e.get(row.id)) {
                target[..raw_exc.len()].copy_from_slice(raw_exc);
            }
            return;
        }
        if pstart + 64 <= ctx.radix_view.payload.len() && res_len + 64 <= target.len() {
            match (self, ctx.meta) {
                (&Self::Nibble16(nibble), _) => {
                    decode_nibble16_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        res_len,
                        nibble,
                        target,
                    );
                }
                (&Self::Radix64(r64), ParsedRadixMeta::Radix64 { alphabet }) => {
                    decode_radix64_simd(
                        ctx.radix_view.payload,
                        pstart..pend,
                        res_len,
                        r64,
                        alphabet,
                        target,
                    );
                }
                (
                    &Self::SkeletonNibble16 { nibble, skel },
                    ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
                ) => {
                    skeleton.decode_row_simd(
                        simd,
                        &ctx.radix_view.payload[pstart..],
                        nibble,
                        skel,
                        target,
                    );
                }
                _ => unreachable!("RadixRegs::load always matches ctx.meta"),
            }
        } else {
            decode_radix_row_scalar(
                ctx.meta,
                &ctx.radix_view.payload[pstart..pend],
                &mut target[..res_len],
            );
        }
    }
}

#[inline]
fn decode_radix_row_scalar(meta: &ParsedRadixMeta, packed: &[u8], target: &mut [u8]) {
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
