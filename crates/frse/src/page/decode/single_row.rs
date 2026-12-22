use std::ops::ControlFlow;

use super::views::{make_german_view_padded, make_inline_view_padded};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::errors::FrseError;
use crate::page::layout::{ResidualLayout, SectionSpan};
use crate::page::repr::{
    FramedPage, GroupLens, PageValidity, RadixGroupBuf, RadixGroupCtx, RawPayloadView,
    delta16_backward_walk,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::slop::SIMD_SLOP;
use crate::util::wire::PACKED_GROUP_SIZE;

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

impl GatherViewsSink<'_> {
    #[inline]
    fn for_each(self, mut decode_row: impl FnMut(usize, &mut [u8])) {
        let const_len = self.lens.constant_value();
        let mut cached_len_group = usize::MAX;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut next_rlen = |row_idx: usize| -> usize {
            if let Some(c) = const_len {
                return c as usize;
            }
            let g = row_idx >> 6;
            if g != cached_len_group {
                let _ = self.lens.unpack_group(g, &mut rlen_buf);
                cached_len_group = g;
            }
            rlen_buf[row_idx & 63] as usize
        };
        if let Some(buf) = self.output {
            let mut write_off = 0usize;
            for &id in self.row_ids {
                let row_idx = id as usize;
                if !self.validity.is_valid(row_idx) {
                    self.out_views.push(0u128);
                    continue;
                }
                let rlen = next_rlen(row_idx);
                if rlen == 0 {
                    self.out_views.push(0u128);
                    continue;
                }
                decode_row(row_idx, &mut buf[write_off..write_off + rlen]);
                let (view, _) = make_german_view_padded(
                    buf,
                    write_off,
                    rlen,
                    self.buffer_id,
                    self.base_offset + narrow::<u32, _>(write_off),
                );
                self.out_views.push(view);
                write_off += rlen;
            }
        } else {
            let mut inline_scratch = [0u8; 16 + SIMD_SLOP];
            for &id in self.row_ids {
                let row_idx = id as usize;
                if !self.validity.is_valid(row_idx) {
                    self.out_views.push(0u128);
                    continue;
                }
                let rlen = next_rlen(row_idx);
                if rlen == 0 {
                    self.out_views.push(0u128);
                    continue;
                }
                assert!(rlen <= 12, "inline-only gather row must be <= 12 bytes");
                decode_row(row_idx, &mut inline_scratch[..rlen]);
                self.out_views
                    .push(make_inline_view_padded(&inline_scratch, 0, rlen));
            }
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

pub(super) fn decode_radix_targets(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    targets: RowTargets<'_>,
) {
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
                |k, d| {
                    let _ =
                        table.decode_prefix_exact(sym_view.stream, tok_offs[k]..tok_offs[k + 1], d);
                },
                |d| {
                    let _ = table.decode_random_access_tokens(
                        sym_view.stream,
                        tok_offs[lane]..tok_offs[lane + 1],
                        d,
                    );
                },
            );
        });
    });
    Ok(())
}

pub(super) fn decode_framed_valid_row(fp: FramedPage<'_>, row_id: usize, target: &mut [u8]) {
    let row_lens = fp.row_lens().expect("trusted row_lens");
    let plens = fp.delta16_prefix_lens().expect("trusted prefix_lens");
    let cp = fp.const_prefix();
    match fp.layout.residuals {
        ResidualLayout::Empty => {}
        ResidualLayout::Raw { payload } if plens.is_none() && cp.is_empty() => {
            // Strict O(1) fast path for plain `Direct + Raw`.
            let off = row_lens.offset_at(row_id) as usize;
            let raw = fp.slice(payload);
            target.copy_from_slice(&raw[off..off + target.len()]);
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } if plens.is_none() => {
            // Strict O(1) fast path for `Direct + Symbol`.
            if !cp.is_empty() {
                target[..cp.len()].copy_from_slice(cp);
                if target.len() == cp.len() {
                    return;
                }
            }
            let sym_view = fp.symbol_view(payload).expect("trusted symbol payload");
            let tok_range = sym_view.tok_span_at(row_id);
            fp.with_symbol_table(symbol_table, |table| {
                let _ = table.decode_random_access_tokens(
                    sym_view.stream,
                    tok_range,
                    &mut target[cp.len()..],
                );
            });
        }
        ResidualLayout::RowLz { payload } if plens.is_none() => {
            // Strict O(1) fast path for `Direct + RowLz`.
            if !cp.is_empty() {
                target[..cp.len()].copy_from_slice(cp);
                if target.len() == cp.len() {
                    return;
                }
            }
            let lz_view = fp.row_lz_view(payload).expect("trusted row_lz payload");
            lz_view.decode_row(row_id, &mut target[cp.len()..]);
        }
        _ => decode_framed_targets(
            fp,
            row_lens,
            plens,
            RowTargets::Single {
                row_id: narrow(row_id),
                target,
            },
        )
        .expect("trusted framed single-row decode"),
    }
}
