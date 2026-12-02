//! Sequential 4-quarter ILP `fearless_simd` decoding and strict `O(1)` (`<= 1` hop) random access.

use std::cell::RefCell;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData};
use crate::mini_block::{GroupKind, MiniBlockIds};
use crate::radix::{
    NibbleSimdRegs, Radix64SimdRegs, RadixExceptions, SkeletonSimdRegs, decode_nibble16_simd,
    decode_radix64_simd,
};
use crate::sym::{SymDict, SymWidth};

/// One disjoint output quarter used by 4-quarter ILP decoders.
struct Quarter<'a> {
    range: Range<usize>,
    base: usize,
    buf: &'a mut [u8],
}

/// One disjoint group quarter used by the 4-quarter `WholeDict` decoder.
struct WholeQuarter<'a> {
    groups: Range<usize>,
    base: usize,
    buf: &'a mut [u8],
    r_dst: &'a mut [u32],
    pos: usize,
    ri: usize,
}

#[inline(always)]
fn split_quarters<T>(
    slice: &mut [T],
    o1: usize,
    o2: usize,
    o3: usize,
) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    let (left, right) = slice.split_at_mut(o2);
    let (q0, q1) = left.split_at_mut(o1);
    let (q2, q3) = right.split_at_mut(o3 - o2);
    (q0, q1, q2, q3)
}

#[inline(always)]
fn make_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    num_rows: usize,
    k1: usize,
    k2: usize,
    k3: usize,
) -> [Quarter<'a>; 4] {
    let (o1, o2, o3) = (
        row_out_offsets[k1] as usize,
        row_out_offsets[k2] as usize,
        row_out_offsets[k3] as usize,
    );
    let (q0, q1, q2, q3) = split_quarters(out, o1, o2, o3);
    [
        Quarter {
            range: 0..k1,
            base: 0,
            buf: q0,
        },
        Quarter {
            range: k1..k2,
            base: o1,
            buf: q1,
        },
        Quarter {
            range: k2..k3,
            base: o2,
            buf: q2,
        },
        Quarter {
            range: k3..num_rows,
            base: o3,
            buf: q3,
        },
    ]
}

/// Interleave per-row decoding across four disjoint output quarters for 4-way memory-level ILP.
#[inline(always)]
fn run_4quarter_rows(
    [q0, q1, q2, q3]: [Quarter<'_>; 4],
    mut decode_row: impl FnMut(usize, usize, &mut [u8]),
) {
    let (mut i0, mut i1, mut i2, mut i3) = (
        q0.range.start,
        q1.range.start,
        q2.range.start,
        q3.range.start,
    );
    while i0 < q0.range.end && i1 < q1.range.end && i2 < q2.range.end && i3 < q3.range.end {
        decode_row(i0, q0.base, q0.buf);
        decode_row(i1, q1.base, q1.buf);
        decode_row(i2, q2.base, q2.buf);
        decode_row(i3, q3.base, q3.buf);
        i0 += 1;
        i1 += 1;
        i2 += 1;
        i3 += 1;
    }
    for (range, base, buf) in [
        (i0..q0.range.end, q0.base, q0.buf),
        (i1..q1.range.end, q1.base, q1.buf),
        (i2..q2.range.end, q2.base, q2.buf),
        (i3..q3.range.end, q3.base, q3.buf),
    ] {
        for r in range {
            decode_row(r, base, buf);
        }
    }
}

/// Patch PFOR sparse radix exceptions after the uniform SIMD pass completes.
#[inline]
fn patch_direct_exceptions(
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    out: &mut [u8],
) {
    if let Some(ex) = exceptions {
        for (r, raw) in ex.iter() {
            let s = row_out_offsets[r] as usize;
            out[s..s + raw.len()].copy_from_slice(raw);
        }
    }
}

/// Patch PFOR sparse radix exceptions after a framed prefix SIMD pass completes.
#[inline]
fn patch_prefix_exceptions(
    exceptions: Option<&RadixExceptions>,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    out: &mut [u8],
) {
    if let Some(ex) = exceptions {
        for (r, raw) in ex.iter() {
            let s = row_out_offsets[r] as usize + prefix.prefix_len(r);
            out[s..s + raw.len()].copy_from_slice(raw);
        }
    }
}

/// Largest row index `e` in `start..=end` such that decoding every row in `start..e` leaves at
/// least `pad` bytes of scratch slack past `row_out_offsets[e] - base` in `buf`.
#[inline(always)]
fn safe_quarter_end(
    row_out_offsets: &[u32],
    start: usize,
    end: usize,
    base: usize,
    buf_len: usize,
    pad: usize,
) -> usize {
    if buf_len < pad {
        return start;
    }
    let lim = buf_len - pad;
    let mut e = end;
    while e > start && row_out_offsets[e] as usize - base > lim {
        e -= 1;
    }
    e
}

/// Split `out` into four 8-row-aligned quarters for prefix-framed 4-quarter ILP decoders.
#[inline(always)]
fn make_prefix_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    num_rows: usize,
) -> Option<[Quarter<'a>; 4]> {
    let k1 = (num_rows / 4) & !7;
    let k2 = (num_rows / 2) & !7;
    let k3 = ((num_rows * 3) / 4) & !7;
    if k1 > 0 && k2 > k1 && k3 > k2 && k3 < num_rows {
        Some(make_quarters(out, row_out_offsets, num_rows, k1, k2, k3))
    } else {
        None
    }
}

/// Split `out` into four 8-row-aligned quarters balanced by residual token count (`offsets`) so
/// skewed blocks with uneven suffix lengths across quarters never stall early in 4-way ILP.
#[inline(always)]
fn make_token_balanced_prefix_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    offsets: &[u32],
    num_rows: usize,
) -> Option<[Quarter<'a>; 4]> {
    let total_toks = offsets[num_rows] as usize;
    if total_toks >= 64 {
        let k1 = offsets.partition_point(|&o| (o as usize) < total_toks / 4) & !7;
        let k2 = offsets.partition_point(|&o| (o as usize) < total_toks / 2) & !7;
        let k3 = offsets.partition_point(|&o| (o as usize) < (total_toks * 3) / 4) & !7;
        if k1 > 0 && k2 > k1 && k3 > k2 && k3 < num_rows {
            return Some(make_quarters(out, row_out_offsets, num_rows, k1, k2, k3));
        }
    }
    make_prefix_quarters(out, row_out_offsets, num_rows)
}

/// Zero-cost prefix writer specialized once outside hot loops by `(PrefixIndex, anchors.max_len)`.
///
/// Caller guarantees `dst.len() >= row_len + 64` (provided by [`safe_quarter_end`]) and
/// `anchors.data` has `+64B` tail padding.
trait PrefixCursor<S: Simd>: Clone {
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize;
}

/// `Stride8Prefix` cursor for `anchors.max_len <= 32`: caches one `u8x32` anchor per 8 rows.
#[derive(Clone)]
struct Stride8Cursor32<'a, S: Simd> {
    anchors: &'a AnchorTable,
    prefix_lens: &'a [u16],
    cur_group: usize,
    v0: u8x32<S>,
}

impl<'a, S: Simd> Stride8Cursor32<'a, S> {
    #[inline(always)]
    fn new(simd: S, anchors: &'a AnchorTable, prefix_lens: &'a [u16]) -> Self {
        Self {
            anchors,
            prefix_lens,
            cur_group: usize::MAX,
            v0: u8x32::splat(simd, 0),
        }
    }
}

impl<S: Simd> PrefixCursor<S> for Stride8Cursor32<'_, S> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let g = row >> 3;
        if g != self.cur_group {
            self.cur_group = g;
            let off = self.anchors.offsets[g] as usize;
            self.v0 = u8x32::from_slice(simd, &self.anchors.data[off..off + 32]);
        }
        self.v0.store_slice(&mut dst[..32]);
        usize::from(self.prefix_lens[row])
    }
}

/// `Stride8Prefix` cursor for `32 < anchors.max_len <= 64`: caches two `u8x32` anchors per 8 rows.
#[derive(Clone)]
struct Stride8Cursor64<'a, S: Simd> {
    anchors: &'a AnchorTable,
    prefix_lens: &'a [u16],
    cur_group: usize,
    v0: u8x32<S>,
    v1: u8x32<S>,
}

impl<'a, S: Simd> Stride8Cursor64<'a, S> {
    #[inline(always)]
    fn new(simd: S, anchors: &'a AnchorTable, prefix_lens: &'a [u16]) -> Self {
        Self {
            anchors,
            prefix_lens,
            cur_group: usize::MAX,
            v0: u8x32::splat(simd, 0),
            v1: u8x32::splat(simd, 0),
        }
    }
}

impl<S: Simd> PrefixCursor<S> for Stride8Cursor64<'_, S> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let g = row >> 3;
        if g != self.cur_group {
            self.cur_group = g;
            let off = self.anchors.offsets[g] as usize;
            self.v0 = u8x32::from_slice(simd, &self.anchors.data[off..off + 32]);
            self.v1 = u8x32::from_slice(simd, &self.anchors.data[off + 32..off + 64]);
        }
        let plen = usize::from(self.prefix_lens[row]);
        self.v0.store_slice(&mut dst[..32]);
        if plen > 32 {
            self.v1.store_slice(&mut dst[32..64]);
        }
        plen
    }
}

/// `Stride8Prefix` cursor for `anchors.max_len > 64`: caches first 64B and `a_off` per 8 rows.
#[derive(Clone)]
struct Stride8CursorGeneral<'a, S: Simd> {
    anchors: &'a AnchorTable,
    prefix_lens: &'a [u16],
    cur_group: usize,
    a_off: usize,
    v0: u8x32<S>,
    v1: u8x32<S>,
}

impl<'a, S: Simd> Stride8CursorGeneral<'a, S> {
    #[inline(always)]
    fn new(simd: S, anchors: &'a AnchorTable, prefix_lens: &'a [u16]) -> Self {
        Self {
            anchors,
            prefix_lens,
            cur_group: usize::MAX,
            a_off: 0,
            v0: u8x32::splat(simd, 0),
            v1: u8x32::splat(simd, 0),
        }
    }
}

impl<S: Simd> PrefixCursor<S> for Stride8CursorGeneral<'_, S> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let g = row >> 3;
        if g != self.cur_group {
            self.cur_group = g;
            let off = self.anchors.offsets[g] as usize;
            self.a_off = off;
            self.v0 = u8x32::from_slice(simd, &self.anchors.data[off..off + 32]);
            self.v1 = u8x32::from_slice(simd, &self.anchors.data[off + 32..off + 64]);
        }
        let plen = usize::from(self.prefix_lens[row]);
        if plen <= 32 {
            self.v0.store_slice(&mut dst[..32]);
        } else if plen <= 64 {
            self.v0.store_slice(&mut dst[..32]);
            self.v1.store_slice(&mut dst[32..64]);
        } else {
            dst[..plen].copy_from_slice(&self.anchors.data[self.a_off..self.a_off + plen]);
        }
        plen
    }
}

/// `PrefixDict` cursor for `anchors.max_len <= 32`: single branchless 32B SIMD copy.
#[derive(Clone)]
struct DictCursor32<'a> {
    anchors: &'a AnchorTable,
    row_anchors: &'a [u8],
}

impl<'a> DictCursor32<'a> {
    #[inline(always)]
    fn new(anchors: &'a AnchorTable, row_anchors: &'a [u8]) -> Self {
        Self {
            anchors,
            row_anchors,
        }
    }
}

impl<S: Simd> PrefixCursor<S> for DictCursor32<'_> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let id = usize::from(self.row_anchors[row]);
        let off = self.anchors.offsets[id] as usize;
        let plen = self.anchors.offsets[id + 1] as usize - off;
        u8x32::from_slice(simd, &self.anchors.data[off..off + 32]).store_slice(&mut dst[..32]);
        plen
    }
}

/// `PrefixDict` cursor for `32 < anchors.max_len <= 64`.
#[derive(Clone)]
struct DictCursor64<'a> {
    anchors: &'a AnchorTable,
    row_anchors: &'a [u8],
}

impl<'a> DictCursor64<'a> {
    #[inline(always)]
    fn new(anchors: &'a AnchorTable, row_anchors: &'a [u8]) -> Self {
        Self {
            anchors,
            row_anchors,
        }
    }
}

impl<S: Simd> PrefixCursor<S> for DictCursor64<'_> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let id = usize::from(self.row_anchors[row]);
        let off = self.anchors.offsets[id] as usize;
        let plen = self.anchors.offsets[id + 1] as usize - off;
        u8x32::from_slice(simd, &self.anchors.data[off..off + 32]).store_slice(&mut dst[..32]);
        if plen > 32 {
            u8x32::from_slice(simd, &self.anchors.data[off + 32..off + 64])
                .store_slice(&mut dst[32..64]);
        }
        plen
    }
}

/// `PrefixDict` cursor for `anchors.max_len > 64`.
#[derive(Clone)]
struct DictCursorGeneral<'a> {
    anchors: &'a AnchorTable,
    row_anchors: &'a [u8],
}

impl<'a> DictCursorGeneral<'a> {
    #[inline(always)]
    fn new(anchors: &'a AnchorTable, row_anchors: &'a [u8]) -> Self {
        Self {
            anchors,
            row_anchors,
        }
    }
}

impl<S: Simd> PrefixCursor<S> for DictCursorGeneral<'_> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let id = usize::from(self.row_anchors[row]);
        let off = self.anchors.offsets[id] as usize;
        let plen = self.anchors.offsets[id + 1] as usize - off;
        if plen <= 32 {
            u8x32::from_slice(simd, &self.anchors.data[off..off + 32]).store_slice(&mut dst[..32]);
        } else if plen <= 64 {
            u8x32::from_slice(simd, &self.anchors.data[off..off + 32]).store_slice(&mut dst[..32]);
            u8x32::from_slice(simd, &self.anchors.data[off + 32..off + 64])
                .store_slice(&mut dst[32..64]);
        } else {
            dst[..plen].copy_from_slice(&self.anchors.data[off..off + plen]);
        }
        plen
    }
}

/// Dispatch a [`PrefixFrame`] to its specialized [`PrefixCursor`] once outside hot loops.
macro_rules! dispatch_prefix_cursor {
    ($simd:expr, $prefix:expr, |$cursor:ident| $body:expr) => {
        match &$prefix.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                let max_len = $prefix.anchors.max_len;
                if max_len <= 32 {
                    let $cursor = Stride8Cursor32::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                } else if max_len <= 64 {
                    let $cursor = Stride8Cursor64::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                } else {
                    let $cursor = Stride8CursorGeneral::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                }
            }
            PrefixIndex::Dict { row_anchors } => {
                let max_len = $prefix.anchors.max_len;
                if max_len <= 32 {
                    let $cursor = DictCursor32::new(&$prefix.anchors, row_anchors);
                    $body
                } else if max_len <= 64 {
                    let $cursor = DictCursor64::new(&$prefix.anchors, row_anchors);
                    $body
                } else {
                    let $cursor = DictCursorGeneral::new(&$prefix.anchors, row_anchors);
                    $body
                }
            }
        }
    };
}

impl FrseBlock {
    // ============================================================================================
    // SEQUENTIAL DECODE (4-QUARTER ILP + PURE `fearless_simd` FAST PATHS)
    // ============================================================================================

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        if self.num_rows == 0 {
            out.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        let needed = self.total_raw_bytes + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }

        match &self.data {
            BlockData::WholeDict {
                anchors,
                ids,
                group_out_offsets,
            } => {
                row_offsets.resize(self.num_rows + 1, 0);
                row_offsets[self.num_rows] = self.total_raw_bytes as u32;
                dispatch!(Level::new(), simd => {
                    decode_whole_dict_simd(
                        simd,
                        anchors,
                        ids,
                        group_out_offsets,
                        self.num_rows,
                        self.ablations.enable_ilp4,
                        out,
                        &mut row_offsets[..self.num_rows],
                    );
                });
            }
            BlockData::Framed {
                prefix,
                row_lens,
                row_out_offsets,
                residuals,
            } => {
                row_offsets.clear();
                row_offsets.extend_from_slice(row_out_offsets);
                dispatch!(Level::new(), simd => {
                    decode_framed_simd(
                        simd,
                        prefix.as_ref(),
                        row_lens,
                        row_out_offsets,
                        residuals,
                        self.num_rows,
                        self.total_raw_bytes,
                        self.ablations.enable_ilp4,
                        out,
                    );
                });
            }
        }
        out.truncate(self.total_raw_bytes);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated `dst`.
    ///
    /// Returns the exact decoded byte length; bytes of `dst` past it are scratch space for
    /// fixed-width SIMD stores.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len() < self.byte_len(row_id) + 64` or `row_id >= self.num_rows()`.
    #[inline(always)]
    pub fn decode_row_into_slice(&self, row_id: usize, dst: &mut [u8]) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                let id = ids.get(row_id) as usize;
                let s = anchors.offsets[id] as usize;
                let len = anchors.offsets[id + 1] as usize - s;
                copy_padded_slice(&anchors.data[s..], len, dst);
                len
            }
            BlockData::Framed {
                prefix: None,
                residuals:
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    },
                ..
            } => {
                // Ultra-fast 1-hop Direct+Sym path: zero `row_lens` load.
                let ts = offsets[row_id] as usize;
                let te = offsets[row_id + 1] as usize;
                dict.decode_ra_tokens(payload, ts, te, dst)
            }
            BlockData::Framed {
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                let total_len = row_lens[row_id] as usize;
                if total_len == 0 {
                    return 0;
                }
                let plen = prefix
                    .as_ref()
                    .map_or(0, |p| copy_prefix_fast(p, row_id, dst));
                let rlen = total_len - plen;
                if rlen == 0 {
                    return total_len;
                }
                let rdst = &mut dst[plen..];
                match residuals {
                    ResidualData::Empty => {}
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => {
                        let ts = offsets[row_id] as usize;
                        let te = offsets[row_id + 1] as usize;
                        dict.decode_ra_tokens(payload, ts, te, rdst);
                    }
                    ResidualData::Raw { offsets, payload } => {
                        let ps = offsets[row_id] as usize;
                        let pe = offsets[row_id + 1] as usize;
                        rdst[..rlen].copy_from_slice(&payload[ps..pe]);
                    }
                    ResidualData::Nibble16 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = NibbleSimdRegs::load(simd, alpha);
                                decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                            });
                        }
                    }
                    ResidualData::SkeletonNibble16 {
                        alpha,
                        skeleton,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = NibbleSimdRegs::load(simd, alpha);
                                skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, rdst);
                            });
                        }
                    }
                    ResidualData::Radix64 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = Radix64SimdRegs::load(simd, alpha);
                                decode_radix64_simd(
                                    simd,
                                    &payload[ps..],
                                    pe - ps,
                                    rlen,
                                    regs,
                                    alpha,
                                    rdst,
                                );
                            });
                        }
                    }
                }
                total_len
            }
        }
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            out.clear();
            out.extend_from_slice(anchors.slice(ids.get(row_id) as usize));
            return;
        }
        let total_len = self.byte_len(row_id);
        if total_len == 0 {
            out.clear();
            return;
        }
        let needed = total_len + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }
        let len = self.decode_row_into_slice(row_id, out);
        out.truncate(len);
    }
}

// ================================================================================================
// WHOLE-DICT 4-QUARTER SIMD DECODER (WRITES `out` AND `row_offsets` IN ONE PASS)
// ================================================================================================

#[inline(always)]
fn copy_anchor_simd16<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    id: usize,
    dst: &mut [u8],
    pos: usize,
) -> usize {
    let s = anchors.offsets[id] as usize;
    let len = anchors.offsets[id + 1] as usize - s;
    u8x16::from_slice(simd, &anchors.data[s..s + 16]).store_slice(&mut dst[pos..pos + 16]);
    pos + len
}

#[inline(always)]
fn copy_anchor_simd32<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    id: usize,
    dst: &mut [u8],
    pos: usize,
) -> usize {
    let s = anchors.offsets[id] as usize;
    let len = anchors.offsets[id + 1] as usize - s;
    u8x32::from_slice(simd, &anchors.data[s..s + 32]).store_slice(&mut dst[pos..pos + 32]);
    pos + len
}

#[inline(always)]
fn copy_anchor_simd64<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    id: usize,
    dst: &mut [u8],
    pos: usize,
) -> usize {
    let s = anchors.offsets[id] as usize;
    let len = anchors.offsets[id + 1] as usize - s;
    if len <= 64 {
        u8x32::from_slice(simd, &anchors.data[s..s + 32]).store_slice(&mut dst[pos..pos + 32]);
        if len > 32 {
            u8x32::from_slice(simd, &anchors.data[s + 32..s + 64])
                .store_slice(&mut dst[pos + 32..pos + 64]);
        }
    } else {
        dst[pos..pos + len].copy_from_slice(&anchors.data[s..s + len]);
    }
    pos + len
}

#[inline(always)]
fn copy_anchor_exact(anchors: &AnchorTable, id: usize, dst: &mut [u8], pos: usize) -> usize {
    let slice = anchors.slice(id);
    dst[pos..pos + slice.len()].copy_from_slice(slice);
    pos + slice.len()
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_whole_dict_simd<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    num_rows: usize,
    enable_ilp4: bool,
    out: &mut [u8],
    row_offsets: &mut [u32],
) {
    let n_groups = ids.group_count();
    let mut grp_bufs = [[0u32; 64]; 4];

    if enable_ilp4 && n_groups >= 8 {
        let (g1, g2, g3) = (n_groups / 4, n_groups / 2, (n_groups * 3) / 4);
        let (o1, o2, o3) = (
            group_out_offsets[g1] as usize,
            group_out_offsets[g2] as usize,
            group_out_offsets[g3] as usize,
        );
        let (b0, b1, b2, b3) = split_quarters(out, o1, o2, o3);
        let (r0, r1, r2, r3) = split_quarters(row_offsets, g1 * 64, g2 * 64, g3 * 64);
        let mut qs = [
            WholeQuarter {
                groups: 0..g1,
                base: 0,
                buf: b0,
                r_dst: r0,
                pos: 0,
                ri: 0,
            },
            WholeQuarter {
                groups: g1..g2,
                base: o1,
                buf: b1,
                r_dst: r1,
                pos: 0,
                ri: 0,
            },
            WholeQuarter {
                groups: g2..g3,
                base: o2,
                buf: b2,
                r_dst: r2,
                pos: 0,
                ri: 0,
            },
            WholeQuarter {
                groups: g3..n_groups,
                base: o3,
                buf: b3,
                r_dst: r3,
                pos: 0,
                ri: 0,
            },
        ];
        let [q0, q1, q2, q3] = &mut qs;
        let [ids0, ids1, ids2, ids3] = &mut grp_bufs;

        while q0.groups.start < q0.groups.end
            && q1.groups.start < q1.groups.end
            && q2.groups.start < q2.groups.end
            && q3.groups.start + 1 < q3.groups.end
        {
            let (cg0, cg1, cg2, cg3) = (
                q0.groups.start,
                q1.groups.start,
                q2.groups.start,
                q3.groups.start,
            );
            if matches!(
                (
                    ids.group_kind(cg0),
                    ids.group_kind(cg1),
                    ids.group_kind(cg2),
                    ids.group_kind(cg3),
                ),
                (
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed,
                    GroupKind::Packed
                )
            ) {
                ids.unpack_group(cg0, 64, ids0);
                ids.unpack_group(cg1, 64, ids1);
                ids.unpack_group(cg2, 64, ids2);
                ids.unpack_group(cg3, 64, ids3);

                let end0 = group_out_offsets[cg0 + 1] as usize - q0.base;
                let end1 = group_out_offsets[cg1 + 1] as usize - q1.base;
                let end2 = group_out_offsets[cg2 + 1] as usize - q2.base;
                let end3 = group_out_offsets[cg3 + 1] as usize - q3.base;

                let (Some(rd0), Some(rd1), Some(rd2), Some(rd3)) = (
                    q0.r_dst[q0.ri..].first_chunk_mut::<64>(),
                    q1.r_dst[q1.ri..].first_chunk_mut::<64>(),
                    q2.r_dst[q2.ri..].first_chunk_mut::<64>(),
                    q3.r_dst[q3.ri..].first_chunk_mut::<64>(),
                ) else {
                    unreachable!("packed whole-dict group always has 64 rows");
                };

                // Hoist the per-group padding check and specialize by `anchors.max_len` so the
                // 64-row inner loop executes with zero length or fallback branches.
                if anchors.max_len <= 16
                    && end0 + 16 <= q0.buf.len()
                    && end1 + 16 <= q1.buf.len()
                    && end2 + 16 <= q2.buf.len()
                    && end3 + 16 <= q3.buf.len()
                {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos =
                            copy_anchor_simd16(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd16(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd16(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd16(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                } else if anchors.max_len <= 32
                    && end0 + 32 <= q0.buf.len()
                    && end1 + 32 <= q1.buf.len()
                    && end2 + 32 <= q2.buf.len()
                    && end3 + 32 <= q3.buf.len()
                {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos =
                            copy_anchor_simd32(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd32(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd32(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd32(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                } else if end0 + 64 <= q0.buf.len()
                    && end1 + 64 <= q1.buf.len()
                    && end2 + 64 <= q2.buf.len()
                    && end3 + 64 <= q3.buf.len()
                {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos =
                            copy_anchor_simd64(simd, anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos =
                            copy_anchor_simd64(simd, anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos =
                            copy_anchor_simd64(simd, anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos =
                            copy_anchor_simd64(simd, anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                } else {
                    for k in 0..64 {
                        rd0[k] = q0.pos as u32;
                        rd1[k] = (q1.base + q1.pos) as u32;
                        rd2[k] = (q2.base + q2.pos) as u32;
                        rd3[k] = (q3.base + q3.pos) as u32;
                        q0.pos = copy_anchor_exact(anchors, ids0[k] as usize, q0.buf, q0.pos);
                        q1.pos = copy_anchor_exact(anchors, ids1[k] as usize, q1.buf, q1.pos);
                        q2.pos = copy_anchor_exact(anchors, ids2[k] as usize, q2.buf, q2.pos);
                        q3.pos = copy_anchor_exact(anchors, ids3[k] as usize, q3.buf, q3.pos);
                    }
                }
                q0.ri += 64;
                q1.ri += 64;
                q2.ri += 64;
                q3.ri += 64;
            } else {
                decode_whole_group(simd, anchors, ids, q0, cg0, 64, ids0);
                decode_whole_group(simd, anchors, ids, q1, cg1, 64, ids1);
                decode_whole_group(simd, anchors, ids, q2, cg2, 64, ids2);
                decode_whole_group(simd, anchors, ids, q3, cg3, 64, ids3);
            }
            q0.groups.start += 1;
            q1.groups.start += 1;
            q2.groups.start += 1;
            q3.groups.start += 1;
        }
        for (q, id_buf) in qs.iter_mut().zip(&mut grp_bufs) {
            for g in q.groups.clone() {
                let count = (num_rows - g * 64).min(64);
                decode_whole_group(simd, anchors, ids, q, g, count, id_buf);
            }
        }
        return;
    }

    let mut q = WholeQuarter {
        groups: 0..n_groups,
        base: 0,
        buf: out,
        r_dst: row_offsets,
        pos: 0,
        ri: 0,
    };
    for g in 0..n_groups {
        let count = (num_rows - g * 64).min(64);
        decode_whole_group(simd, anchors, ids, &mut q, g, count, &mut grp_bufs[0]);
    }
}

#[inline(always)]
fn decode_whole_group<S: Simd>(
    simd: S,
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    q: &mut WholeQuarter<'_>,
    g: usize,
    count: usize,
    grp_ids: &mut [u32; 64],
) {
    let r_dst = &mut q.r_dst[q.ri..q.ri + count];
    match ids.group_kind(g) {
        GroupKind::Constant(c) => {
            let slice = anchors.slice(c as usize);
            let len = slice.len();
            let mut abs = (q.base + q.pos) as u32;
            for slot in r_dst.iter_mut() {
                *slot = abs;
                abs += len as u32;
            }
            if len > 0 && count > 0 {
                q.buf[q.pos..q.pos + len].copy_from_slice(slice);
                let total = len * count;
                let mut filled = len;
                while filled < total {
                    let step = filled.min(total - filled);
                    q.buf.copy_within(q.pos..q.pos + step, q.pos + filled);
                    filled += step;
                }
                q.pos += total;
            }
        }
        GroupKind::Packed => {
            ids.unpack_group(g, count, grp_ids);
            if anchors.max_len <= 16 && q.buf.len() >= 16 {
                let lim = q.buf.len() - 16;
                for (slot, &id) in r_dst.iter_mut().zip(grp_ids.iter()).take(count) {
                    *slot = (q.base + q.pos) as u32;
                    let idx = id as usize;
                    q.pos = if q.pos <= lim {
                        copy_anchor_simd16(simd, anchors, idx, q.buf, q.pos)
                    } else {
                        copy_anchor_exact(anchors, idx, q.buf, q.pos)
                    };
                }
            } else if anchors.max_len <= 32 && q.buf.len() >= 32 {
                let lim = q.buf.len() - 32;
                for (slot, &id) in r_dst.iter_mut().zip(grp_ids.iter()).take(count) {
                    *slot = (q.base + q.pos) as u32;
                    let idx = id as usize;
                    q.pos = if q.pos <= lim {
                        copy_anchor_simd32(simd, anchors, idx, q.buf, q.pos)
                    } else {
                        copy_anchor_exact(anchors, idx, q.buf, q.pos)
                    };
                }
            } else {
                let lim = q.buf.len().saturating_sub(64);
                let fast = anchors.max_len <= 64 && q.buf.len() >= 64;
                for (slot, &id) in r_dst.iter_mut().zip(grp_ids.iter()).take(count) {
                    *slot = (q.base + q.pos) as u32;
                    let idx = id as usize;
                    q.pos = if fast && q.pos <= lim {
                        copy_anchor_simd64(simd, anchors, idx, q.buf, q.pos)
                    } else {
                        copy_anchor_exact(anchors, idx, q.buf, q.pos)
                    };
                }
            }
        }
    }
    q.ri += count;
}

// ================================================================================================
// FRAMED (`Direct` / `Stride8Prefix` / `PrefixDict`) 4-QUARTER SIMD DECODERS
// ================================================================================================

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_framed_simd<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    total_raw_bytes: usize,
    enable_ilp4: bool,
    out: &mut [u8],
) {
    match (prefix, residuals) {
        (None, ResidualData::Empty) => {}
        (None, ResidualData::Raw { payload, .. }) => {
            out[..total_raw_bytes].copy_from_slice(&payload[..total_raw_bytes]);
        }

        // Direct + Sym (flat continuous 4-quarter ILP for both `U8` and `U12`).
        (
            None,
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            },
        ) => {
            if enable_ilp4 && num_rows >= 16 {
                let (k1, k2, k3) = (num_rows / 4, num_rows / 2, (num_rows * 3) / 4);
                let (q0, q1, q2, q3) = split_quarters(
                    out,
                    row_out_offsets[k1] as usize,
                    row_out_offsets[k2] as usize,
                    row_out_offsets[k3] as usize,
                );
                match dict.width {
                    SymWidth::U8 => {
                        dict.decode_4quarter_u8(
                            simd,
                            &payload[0..offsets[k1] as usize],
                            q0,
                            &payload[offsets[k1] as usize..offsets[k2] as usize],
                            q1,
                            &payload[offsets[k2] as usize..offsets[k3] as usize],
                            q2,
                            &payload[offsets[k3] as usize..offsets[num_rows] as usize],
                            q3,
                        );
                    }
                    SymWidth::U12 => {
                        dict.decode_4quarter_u12(
                            simd,
                            payload,
                            0,
                            offsets[k1] as usize,
                            q0,
                            offsets[k1] as usize,
                            offsets[k2] as usize,
                            q1,
                            offsets[k2] as usize,
                            offsets[k3] as usize,
                            q2,
                            offsets[k3] as usize,
                            offsets[num_rows] as usize,
                            q3,
                        );
                    }
                }
                return;
            }
            for r in 0..num_rows {
                let s = row_out_offsets[r] as usize;
                let ts = offsets[r] as usize;
                let te = offsets[r + 1] as usize;
                decode_sym_tokens(
                    simd,
                    dict,
                    payload,
                    ts,
                    te,
                    &mut out[s..],
                    row_lens[r] as usize,
                );
            }
        }

        // Direct + Nibble16 (4-quarter preloaded LUT + optional PFOR exception post-pass).
        (
            None,
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            },
        ) => {
            let regs = NibbleSimdRegs::load(simd, alpha);
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let len = row_lens[r] as usize;
                    let local = row_out_offsets[r] as usize - base;
                    decode_nibble16_simd(
                        simd,
                        &payload[ps..],
                        len,
                        regs,
                        alpha,
                        &mut dst_q[local..],
                    );
                }
            };
            if enable_ilp4 && num_rows >= 32 {
                let qs = make_quarters(
                    out,
                    row_out_offsets,
                    num_rows,
                    num_rows / 4,
                    num_rows / 2,
                    (num_rows * 3) / 4,
                );
                run_4quarter_rows(qs, decode_row);
            } else {
                for r in 0..num_rows {
                    decode_row(r, 0, out);
                }
            }
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }

        // Direct + SkeletonNibble16 (4-quarter preloaded LUT + scatter + optional PFOR patch).
        (
            None,
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            },
        ) => {
            let regs = NibbleSimdRegs::load(simd, alpha);
            let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let local = row_out_offsets[r] as usize - base;
                    let dst = &mut dst_q[local..];
                    if skel_regs.fast && payload.len() - ps >= 16 {
                        skeleton.decode_fast_simd(simd, &payload[ps..], regs, skel_regs, dst);
                    } else {
                        skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, dst);
                    }
                }
            };
            if enable_ilp4 && num_rows >= 32 {
                let qs = make_quarters(
                    out,
                    row_out_offsets,
                    num_rows,
                    num_rows / 4,
                    num_rows / 2,
                    (num_rows * 3) / 4,
                );
                run_4quarter_rows(qs, decode_row);
            } else {
                for r in 0..num_rows {
                    decode_row(r, 0, out);
                }
            }
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }

        // Direct + Radix64 (4-quarter preloaded 64B LUT + optional PFOR exception post-pass).
        (
            None,
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            },
        ) => {
            let regs = Radix64SimdRegs::load(simd, alpha);
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let len = row_lens[r] as usize;
                    let local = row_out_offsets[r] as usize - base;
                    decode_radix64_simd(
                        simd,
                        &payload[ps..],
                        pe - ps,
                        len,
                        regs,
                        alpha,
                        &mut dst_q[local..],
                    );
                }
            };
            if enable_ilp4 && num_rows >= 32 {
                let qs = make_quarters(
                    out,
                    row_out_offsets,
                    num_rows,
                    num_rows / 4,
                    num_rows / 2,
                    (num_rows * 3) / 4,
                );
                run_4quarter_rows(qs, decode_row);
            } else {
                for r in 0..num_rows {
                    decode_row(r, 0, out);
                }
            }
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }

        // PrefixFrame (`Stride8Prefix` or `PrefixDict`) + Sym -> L1-batched 2-pass 4-quarter ILP.
        (
            Some(p),
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            },
        ) if enable_ilp4 && num_rows >= 32 => {
            if let Some(qs) =
                make_token_balanced_prefix_quarters(out, row_out_offsets, offsets, num_rows)
            {
                decode_prefix_sym_batched_entry(
                    p,
                    dict,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    payload,
                    qs,
                );
                return;
            }
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }

        // PrefixFrame + Nibble16 -> 4-quarter hoisted cursor + preloaded LUT + PFOR patch.
        (
            Some(p),
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            },
        ) if enable_ilp4 && num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_nibble16_entry(
                    p,
                    alpha,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    payload,
                    qs,
                );
                patch_prefix_exceptions(exceptions.as_deref(), p, row_out_offsets, out);
                return;
            }
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }

        // PrefixFrame + SkeletonNibble16 -> 4-quarter hoisted cursor + fast scatter + PFOR patch.
        (
            Some(p),
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            },
        ) if enable_ilp4 && num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_skeleton_entry(
                    p,
                    alpha,
                    skeleton,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    payload,
                    qs,
                );
                patch_prefix_exceptions(exceptions.as_deref(), p, row_out_offsets, out);
                return;
            }
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }

        // PrefixFrame + Radix64 -> 4-quarter hoisted cursor + preloaded 64B LUT + PFOR patch.
        (
            Some(p),
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            },
        ) if enable_ilp4 && num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_radix64_entry(
                    p,
                    alpha,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    payload,
                    qs,
                );
                patch_prefix_exceptions(exceptions.as_deref(), p, row_out_offsets, out);
                return;
            }
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }

        // PrefixFrame + Raw -> 4-quarter hoisted cursor + raw suffix copy.
        (Some(p), ResidualData::Raw { offsets, payload }) if enable_ilp4 && num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_raw_entry(p, row_lens, row_out_offsets, offsets, payload, qs);
                return;
            }
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }

        (Some(p), _) => {
            decode_prefix_general(simd, p, row_lens, row_out_offsets, residuals, num_rows, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_prefix_nibble16_entry(
    prefix: &PrefixFrame,
    alpha: &crate::radix::Alpha16,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    qs: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        let regs = NibbleSimdRegs::load(simd, alpha);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_4q(
                simd,
                prefix,
                row_lens,
                row_out_offsets,
                qs,
                cursor,
                |r, rlen, rdst| {
                    let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                    if ps < pe {
                        decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                    }
                },
            );
        });
    });
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_prefix_skeleton_entry(
    prefix: &PrefixFrame,
    alpha: &crate::radix::Alpha16,
    skeleton: &crate::radix::SkeletonTemplate,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    qs: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        let regs = NibbleSimdRegs::load(simd, alpha);
        let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_4q(
                simd,
                prefix,
                row_lens,
                row_out_offsets,
                qs,
                cursor,
                |r, _rlen, rdst| {
                    let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                    if ps < pe {
                        if skel_regs.fast && payload.len() - ps >= 16 {
                            skeleton.decode_fast_simd(simd, &payload[ps..], regs, skel_regs, rdst);
                        } else {
                            skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, rdst);
                        }
                    }
                },
            );
        });
    });
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_prefix_radix64_entry(
    prefix: &PrefixFrame,
    alpha: &crate::radix::Alpha64,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    qs: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        let regs = Radix64SimdRegs::load(simd, alpha);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_4q(
                simd,
                prefix,
                row_lens,
                row_out_offsets,
                qs,
                cursor,
                |r, rlen, rdst| {
                    let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                    if ps < pe {
                        decode_radix64_simd(simd, &payload[ps..], pe - ps, rlen, regs, alpha, rdst);
                    }
                },
            );
        });
    });
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_prefix_raw_entry(
    prefix: &PrefixFrame,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    qs: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_4q(
                simd,
                prefix,
                row_lens,
                row_out_offsets,
                qs,
                cursor,
                |r, rlen, rdst| {
                    if rlen > 0 {
                        let ps = offsets[r] as usize;
                        rdst[..rlen].copy_from_slice(&payload[ps..ps + rlen]);
                    }
                },
            );
        });
    });
}

/// 4-quarter row-interleaved prefix + residual decoder with hoisted [`PrefixCursor`] and
/// incremental output cursors (`q.p += row_lens[r]`, zero `row_out_offsets` loads in hot loop).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_prefix_rows_4q<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    prefix: &PrefixFrame,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    [q0, q1, q2, q3]: [Quarter<'_>; 4],
    cursor: C,
    mut decode_res: impl FnMut(usize, usize, &mut [u8]),
) {
    const PAD: usize = 64;

    let se0 = safe_quarter_end(
        row_out_offsets,
        q0.range.start,
        q0.range.end,
        q0.base,
        q0.buf.len(),
        PAD,
    );
    let se1 = safe_quarter_end(
        row_out_offsets,
        q1.range.start,
        q1.range.end,
        q1.base,
        q1.buf.len(),
        PAD,
    );
    let se2 = safe_quarter_end(
        row_out_offsets,
        q2.range.start,
        q2.range.end,
        q2.base,
        q2.buf.len(),
        PAD,
    );
    let se3 = safe_quarter_end(
        row_out_offsets,
        q3.range.start,
        q3.range.end,
        q3.base,
        q3.buf.len(),
        PAD,
    );

    let (mut c0, mut c1, mut c2, mut c3) = (cursor.clone(), cursor.clone(), cursor.clone(), cursor);
    let (mut i0, mut i1, mut i2, mut i3) = (
        q0.range.start,
        q1.range.start,
        q2.range.start,
        q3.range.start,
    );
    let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

    while i0 < se0 && i1 < se1 && i2 < se2 && i3 < se3 {
        let tot0 = row_lens[i0] as usize;
        let plen0 = c0.write_prefix_fast(simd, i0, &mut q0.buf[p0..]);
        decode_res(i0, tot0 - plen0, &mut q0.buf[p0 + plen0..]);
        p0 += tot0;
        i0 += 1;

        let tot1 = row_lens[i1] as usize;
        let plen1 = c1.write_prefix_fast(simd, i1, &mut q1.buf[p1..]);
        decode_res(i1, tot1 - plen1, &mut q1.buf[p1 + plen1..]);
        p1 += tot1;
        i1 += 1;

        let tot2 = row_lens[i2] as usize;
        let plen2 = c2.write_prefix_fast(simd, i2, &mut q2.buf[p2..]);
        decode_res(i2, tot2 - plen2, &mut q2.buf[p2 + plen2..]);
        p2 += tot2;
        i2 += 1;

        let tot3 = row_lens[i3] as usize;
        let plen3 = c3.write_prefix_fast(simd, i3, &mut q3.buf[p3..]);
        decode_res(i3, tot3 - plen3, &mut q3.buf[p3 + plen3..]);
        p3 += tot3;
        i3 += 1;
    }

    for (range, base, buf) in [
        (i0..q0.range.end, q0.base, q0.buf),
        (i1..q1.range.end, q1.base, q1.buf),
        (i2..q2.range.end, q2.base, q2.buf),
        (i3..q3.range.end, q3.base, q3.buf),
    ] {
        for r in range {
            let local = row_out_offsets[r] as usize - base;
            let plen = copy_prefix_simd(simd, prefix, r, &mut buf[local..]);
            let rlen = row_lens[r] as usize - plen;
            if rlen > 0 {
                decode_res(r, rlen, &mut buf[local + plen..]);
            }
        }
    }
}

/// Find the largest batch end `be` in `start..=end` whose total residual byte length fits within
/// `max_res_bytes` (capped at `MAX_ROWS` rows so empty-suffix batches stay bounded).
#[inline(always)]
fn next_prefix_batch_end(
    prefix: &PrefixFrame,
    row_lens: &[u32],
    start: usize,
    end: usize,
    max_res_bytes: usize,
) -> usize {
    const MAX_ROWS: usize = 1024;
    let lim = end.min(start + MAX_ROWS);
    let mut acc = 0usize;
    let mut be = start;
    match &prefix.index {
        PrefixIndex::Stride8 { prefix_lens } => {
            while be < lim {
                let rlen = row_lens[be] as usize - usize::from(prefix_lens[be]);
                if acc + rlen > max_res_bytes {
                    break;
                }
                acc += rlen;
                be += 1;
            }
        }
        PrefixIndex::Dict { row_anchors } => {
            let anc_offs = &prefix.anchors.offsets;
            while be < lim {
                let id = usize::from(row_anchors[be]);
                let plen = (anc_offs[id + 1] - anc_offs[id]) as usize;
                let rlen = row_lens[be] as usize - plen;
                if acc + rlen > max_res_bytes {
                    break;
                }
                acc += rlen;
                be += 1;
            }
        }
    }
    be
}

/// Stitch a batch of rows for one quarter: write hoisted cached prefixes and copy L1-hot decoded
/// suffixes from `scratch` into `buf` starting at `p`.
#[inline(always)]
fn stitch_prefix_batch<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    cursor: &mut C,
    row_lens: &[u32],
    range: Range<usize>,
    scratch: &[u8],
    buf: &mut [u8],
    mut p: usize,
) -> usize {
    let mut sp = 0usize;
    for r in range {
        let tot = row_lens[r] as usize;
        let plen = cursor.write_prefix_fast(simd, r, &mut buf[p..]);
        let rlen = tot - plen;
        if rlen > 0 {
            let dst = &mut buf[p + plen..];
            if rlen <= 32 {
                u8x32::from_slice(simd, &scratch[sp..sp + 32]).store_slice(&mut dst[..32]);
            } else if rlen <= 64 {
                u8x32::from_slice(simd, &scratch[sp..sp + 32]).store_slice(&mut dst[..32]);
                u8x32::from_slice(simd, &scratch[sp + 32..sp + 64]).store_slice(&mut dst[32..64]);
            } else {
                dst[..rlen].copy_from_slice(&scratch[sp..sp + rlen]);
            }
            sp += rlen;
        }
        p += tot;
    }
    p
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_one_prefix_sym_row<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    dict: &SymDict,
    row_lens: &[u32],
    offsets: &[u32],
    pay: &[u8],
    r: usize,
    buf: &mut [u8],
    p: &mut usize,
) {
    let tot = row_lens[r] as usize;
    let plen = copy_prefix_simd(simd, prefix, r, &mut buf[*p..]);
    let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
    if ts != te {
        decode_sym_tokens(simd, dict, pay, ts, te, &mut buf[*p + plen..], tot - plen);
    }
    *p += tot;
}

/// Dispatch Pass 2 stitching for one quarter batch (`i..be`) by `(PrefixIndex, max_len)`.
/// Called once per ~100-row batch (~1 ns), avoiding monomorphizing `decode_4quarter_u12/u8` 6x.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stitch_prefix_batch_dispatch<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_lens: &[u32],
    r0: Range<usize>,
    s0: &[u8],
    b0: &mut [u8],
    p0: &mut usize,
    r1: Range<usize>,
    s1: &[u8],
    b1: &mut [u8],
    p1: &mut usize,
    r2: Range<usize>,
    s2: &[u8],
    b2: &mut [u8],
    p2: &mut usize,
    r3: Range<usize>,
    s3: &[u8],
    b3: &mut [u8],
    p3: &mut usize,
) {
    dispatch_prefix_cursor!(simd, prefix, |cursor| {
        let mut c = cursor;
        *p0 = stitch_prefix_batch(simd, &mut c, row_lens, r0, s0, b0, *p0);
        *p1 = stitch_prefix_batch(simd, &mut c, row_lens, r1, s1, b1, *p1);
        *p2 = stitch_prefix_batch(simd, &mut c, row_lens, r2, s2, b2, *p2);
        *p3 = stitch_prefix_batch(simd, &mut c, row_lens, r3, s3, b3, *p3);
    });
}

const PREFIX_SCRATCH_CAP: usize = 8192;

thread_local! {
    /// Reusable per-thread L1-resident 4x8 KB suffix scratch buffers (zero per-block `memset`).
    static PREFIX_SYM_SCRATCH: RefCell<Box<[[u8; PREFIX_SCRATCH_CAP]; 4]>> =
        RefCell::new(Box::new([[0u8; PREFIX_SCRATCH_CAP]; 4]));
}

/// L1-batched 2-pass 4-quarter SIMD decoder for `PrefixFrame + Sym` (`U8` and `U12`).
///
/// Pass 1 decodes balanced multi-row suffix batches across all four quarters using the flat
/// 4-quarter `SymDict` decoders into four reusable 8 KB L1-resident scratch buffers (100% 4-way
/// ILP with zero per-row uneven-suffix stalls and zero per-call zero-initialization). Pass 2
/// stitches hoisted cached prefixes + L1-hot suffixes sequentially into each output quarter.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_prefix_sym_batched_entry(
    prefix: &PrefixFrame,
    dict: &SymDict,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    pay: &[u8],
    qs: [Quarter<'_>; 4],
) {
    PREFIX_SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            dispatch!(Level::new(), simd => {
                decode_prefix_sym_batched(
                    simd,
                    prefix,
                    dict,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    pay,
                    qs,
                    &mut guard,
                );
            });
        } else {
            let mut fallback = [[0u8; PREFIX_SCRATCH_CAP]; 4];
            dispatch!(Level::new(), simd => {
                decode_prefix_sym_batched(
                    simd,
                    prefix,
                    dict,
                    row_lens,
                    row_out_offsets,
                    offsets,
                    pay,
                    qs,
                    &mut fallback,
                );
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_prefix_sym_batched<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    dict: &SymDict,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    offsets: &[u32],
    pay: &[u8],
    [q0, q1, q2, q3]: [Quarter<'_>; 4],
    scratch: &mut [[u8; PREFIX_SCRATCH_CAP]; 4],
) {
    const PAD: usize = 64;
    const SCRATCH_LIM: usize = PREFIX_SCRATCH_CAP - 128;

    let se0 = safe_quarter_end(
        row_out_offsets,
        q0.range.start,
        q0.range.end,
        q0.base,
        q0.buf.len(),
        PAD,
    );
    let se1 = safe_quarter_end(
        row_out_offsets,
        q1.range.start,
        q1.range.end,
        q1.base,
        q1.buf.len(),
        PAD,
    );
    let se2 = safe_quarter_end(
        row_out_offsets,
        q2.range.start,
        q2.range.end,
        q2.base,
        q2.buf.len(),
        PAD,
    );
    let se3 = safe_quarter_end(
        row_out_offsets,
        q3.range.start,
        q3.range.end,
        q3.base,
        q3.buf.len(),
        PAD,
    );

    let [s0, s1, s2, s3] = scratch;

    let (mut i0, mut i1, mut i2, mut i3) = (
        q0.range.start,
        q1.range.start,
        q2.range.start,
        q3.range.start,
    );
    let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

    while i0 < se0 && i1 < se1 && i2 < se2 && i3 < se3 {
        let be0 = next_prefix_batch_end(prefix, row_lens, i0, se0, SCRATCH_LIM);
        let be1 = next_prefix_batch_end(prefix, row_lens, i1, se1, SCRATCH_LIM);
        let be2 = next_prefix_batch_end(prefix, row_lens, i2, se2, SCRATCH_LIM);
        let be3 = next_prefix_batch_end(prefix, row_lens, i3, se3, SCRATCH_LIM);

        if be0 == i0 || be1 == i1 || be2 == i2 || be3 == i3 {
            if be0 == i0 {
                decode_one_prefix_sym_row(
                    simd, prefix, dict, row_lens, offsets, pay, i0, q0.buf, &mut p0,
                );
                i0 += 1;
            }
            if be1 == i1 {
                decode_one_prefix_sym_row(
                    simd, prefix, dict, row_lens, offsets, pay, i1, q1.buf, &mut p1,
                );
                i1 += 1;
            }
            if be2 == i2 {
                decode_one_prefix_sym_row(
                    simd, prefix, dict, row_lens, offsets, pay, i2, q2.buf, &mut p2,
                );
                i2 += 1;
            }
            if be3 == i3 {
                decode_one_prefix_sym_row(
                    simd, prefix, dict, row_lens, offsets, pay, i3, q3.buf, &mut p3,
                );
                i3 += 1;
            }
            continue;
        }

        let (ts0, te0) = (offsets[i0] as usize, offsets[be0] as usize);
        let (ts1, te1) = (offsets[i1] as usize, offsets[be1] as usize);
        let (ts2, te2) = (offsets[i2] as usize, offsets[be2] as usize);
        let (ts3, te3) = (offsets[i3] as usize, offsets[be3] as usize);

        match dict.width {
            SymWidth::U8 => {
                dict.decode_4quarter_u8(
                    simd,
                    &pay[ts0..te0],
                    s0,
                    &pay[ts1..te1],
                    s1,
                    &pay[ts2..te2],
                    s2,
                    &pay[ts3..te3],
                    s3,
                );
            }
            SymWidth::U12 => {
                dict.decode_4quarter_u12(
                    simd, pay, ts0, te0, s0, ts1, te1, s1, ts2, te2, s2, ts3, te3, s3,
                );
            }
        }

        stitch_prefix_batch_dispatch(
            simd,
            prefix,
            row_lens,
            i0..be0,
            &*s0,
            q0.buf,
            &mut p0,
            i1..be1,
            &*s1,
            q1.buf,
            &mut p1,
            i2..be2,
            &*s2,
            q2.buf,
            &mut p2,
            i3..be3,
            &*s3,
            q3.buf,
            &mut p3,
        );

        i0 = be0;
        i1 = be1;
        i2 = be2;
        i3 = be3;
    }

    for (range, base, buf) in [
        (i0..q0.range.end, q0.base, q0.buf),
        (i1..q1.range.end, q1.base, q1.buf),
        (i2..q2.range.end, q2.base, q2.buf),
        (i3..q3.range.end, q3.base, q3.buf),
    ] {
        for r in range {
            let local = row_out_offsets[r] as usize - base;
            let plen = copy_prefix_simd(simd, prefix, r, &mut buf[local..]);
            let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ts != te {
                let rlen = row_lens[r] as usize - plen;
                decode_sym_tokens(simd, dict, pay, ts, te, &mut buf[local + plen..], rlen);
            }
        }
    }
}

#[inline(always)]
fn decode_prefix_general<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_lens: &[u32],
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    out: &mut [u8],
) {
    let nib_regs = match residuals {
        ResidualData::Nibble16 { alpha, .. } | ResidualData::SkeletonNibble16 { alpha, .. } => {
            Some(NibbleSimdRegs::load(simd, alpha))
        }
        _ => None,
    };
    let skel_regs = match residuals {
        ResidualData::SkeletonNibble16 { skeleton, .. } => {
            Some(SkeletonSimdRegs::load(simd, skeleton))
        }
        _ => None,
    };
    let r64_regs = match residuals {
        ResidualData::Radix64 { alpha, .. } => Some(Radix64SimdRegs::load(simd, alpha)),
        _ => None,
    };
    for r in 0..num_rows {
        let start = row_out_offsets[r] as usize;
        let plen = copy_prefix_simd(simd, prefix, r, &mut out[start..]);
        let rlen = row_lens[r] as usize - plen;
        if rlen == 0 {
            continue;
        }
        let rdst = &mut out[start + plen..];
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                rdst[..rlen].copy_from_slice(&payload[ps..pe]);
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
                decode_sym_tokens(simd, dict, payload, ts, te, rdst, rlen);
            }
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                ..
            } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let Some(regs) = nib_regs else { unreachable!() };
                    decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                }
            }
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                ..
            } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let (Some(regs), Some(sregs)) = (nib_regs, skel_regs) else {
                        unreachable!()
                    };
                    if sregs.fast && payload.len() - ps >= 16 {
                        skeleton.decode_fast_simd(simd, &payload[ps..], regs, sregs, rdst);
                    } else {
                        skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, rdst);
                    }
                }
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                ..
            } => {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if ps < pe {
                    let Some(regs) = r64_regs else { unreachable!() };
                    decode_radix64_simd(simd, &payload[ps..], pe - ps, rlen, regs, alpha, rdst);
                }
            }
        }
    }
    patch_prefix_exceptions(residuals.exceptions(), prefix, row_out_offsets, out);
}
#[inline(always)]
fn copy_prefix_simd<S: Simd>(simd: S, prefix: &PrefixFrame, r: usize, dst: &mut [u8]) -> usize {
    let (a_off, plen) = prefix.anchor_off_and_len(r);
    if plen == 0 {
        return 0;
    }
    if plen <= 64 && dst.len() >= 64 {
        u8x32::from_slice(simd, &prefix.anchors.data[a_off..a_off + 32])
            .store_slice(&mut dst[0..32]);
        if plen > 32 {
            u8x32::from_slice(simd, &prefix.anchors.data[a_off + 32..a_off + 64])
                .store_slice(&mut dst[32..64]);
        }
    } else {
        dst[..plen].copy_from_slice(&prefix.anchors.data[a_off..a_off + plen]);
    }
    plen
}

#[inline(always)]
fn copy_prefix_fast(prefix: &PrefixFrame, r: usize, dst: &mut [u8]) -> usize {
    let (a_off, plen) = prefix.anchor_off_and_len(r);
    if plen == 0 {
        return 0;
    }
    copy_padded_slice(&prefix.anchors.data[a_off..], plen, dst);
    plen
}

#[inline(always)]
fn decode_sym_tokens<S: Simd>(
    simd: S,
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    dst: &mut [u8],
    rlen: usize,
) {
    if dst.len() >= rlen + 16 {
        match dict.width {
            SymWidth::U8 => {
                dict.decode_u8_single(simd, &payload[ts..te], dst);
            }
            SymWidth::U12 => {
                dict.decode_u12_tokens_simd(simd, payload, ts, te, dst);
            }
        }
    } else {
        match dict.width {
            SymWidth::U8 => dict.finish_u8_safe(&payload[ts..te], dst, 0),
            SymWidth::U12 => dict.finish_u12_safe(payload, ts, te, dst, 0),
        }
    }
}

/// Fixed-width copy helper when both `src` and `dst` have at least `+64B` tail padding.
#[inline(always)]
fn copy_padded_slice(src: &[u8], len: usize, dst: &mut [u8]) {
    if len <= 16 {
        dst[..16].copy_from_slice(&src[..16]);
    } else if len <= 32 {
        dst[..32].copy_from_slice(&src[..32]);
    } else if len <= 64 {
        dst[..64].copy_from_slice(&src[..64]);
    } else {
        dst[..len].copy_from_slice(&src[..len]);
    }
}
