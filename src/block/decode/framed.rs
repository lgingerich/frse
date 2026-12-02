//! Framed (`Direct` / `Stride8Prefix` / `PrefixDict`) 4-quarter ILP `fearless_simd` decoders
//! including specialized [`PrefixCursor`] writers and L1-batched two-pass `Prefix + Sym`.

use std::cell::RefCell;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x32};

use super::super::{
    AnchorTable, PrefixFrame, PrefixIndex, ResidualData, raw_row_span, row_len, skel_row_span,
};
use super::split_quarters;
use crate::codecs::radix::{
    Alpha16, Alpha64, NibbleSimdRegs, Radix64SimdRegs, RadixExceptions, SkeletonSimdRegs,
    SkeletonTemplate, decode_nibble16_simd, decode_radix64_simd,
};
use crate::codecs::sym::{SymDict, SymWidth};

const PREFIX_SCRATCH_CAP: usize = 8192;

/// Reusable L1-resident 4x8 KB suffix scratch buffer for 2-pass `PrefixFrame + Sym` decoding.
pub(crate) struct PrefixDecodeScratch {
    buf: [[u8; PREFIX_SCRATCH_CAP]; 4],
}

/// Lazy allocation slot holding a [`PrefixDecodeScratch`] workspace.
pub(crate) type PrefixDecodeScratchSlot = Option<Box<PrefixDecodeScratch>>;

impl PrefixDecodeScratch {
    pub(crate) fn new() -> Self {
        Self {
            buf: [[0u8; PREFIX_SCRATCH_CAP]; 4],
        }
    }
}

thread_local! {
    /// Lazily allocated, releasable per-thread L1-resident 4x8 KB suffix scratch buffer.
    static PREFIX_SYM_SCRATCH: RefCell<Option<Box<PrefixDecodeScratch>>> =
        const { RefCell::new(None) };
}

/// Release the current thread's lazily allocated `PrefixFrame + Sym` decode scratch buffer.
pub(crate) fn release_decode_thread_scratch() {
    PREFIX_SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = None;
        }
    });
}

fn with_prefix_decode_scratch(
    explicit: Option<&mut PrefixDecodeScratchSlot>,
    f: impl FnOnce(&mut [[u8; PREFIX_SCRATCH_CAP]; 4]),
) {
    if let Some(slot) = explicit {
        let sc = slot.get_or_insert_with(|| Box::new(PrefixDecodeScratch::new()));
        f(&mut sc.buf);
        return;
    }
    PREFIX_SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let sc = guard.get_or_insert_with(|| Box::new(PrefixDecodeScratch::new()));
            f(&mut sc.buf);
        } else {
            let mut fallback = Box::new(PrefixDecodeScratch::new());
            f(&mut fallback.buf);
        }
    });
}

/// One disjoint output quarter used by 4-quarter ILP decoders.
struct Quarter<'a> {
    range: Range<usize>,
    base: usize,
    buf: &'a mut [u8],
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
        let k3 = offsets
            .partition_point(|&o| (o as usize) < (((total_toks as u64) * 3) / 4) as usize)
            & !7;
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn decode_framed_simd<S: Simd>(
    simd: S,
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    total_raw_bytes: usize,
    out: &mut [u8],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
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
            if num_rows >= 16 {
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
                    row_len(row_out_offsets, r),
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
                    let len = row_len(row_out_offsets, r);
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
            if num_rows >= 32 {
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
            let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
            let offs_ref = offsets.as_deref();
            let decode_row = |r: usize, base: usize, dst_q: &mut [u8]| {
                let (ps, pe) = skel_row_span(offs_ref, skel_plen, r);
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
            if num_rows >= 32 {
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
                    let len = row_len(row_out_offsets, r);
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
            if num_rows >= 32 {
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
        ) if num_rows >= 32 => {
            if let Some(qs) =
                make_token_balanced_prefix_quarters(out, row_out_offsets, offsets, num_rows)
            {
                decode_prefix_sym_batched_entry(
                    p,
                    dict,
                    row_out_offsets,
                    offsets,
                    payload,
                    qs,
                    prefix_scratch,
                );
                return;
            }
            decode_prefix_general(simd, p, row_out_offsets, residuals, num_rows, out);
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
        ) if num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_nibble16_entry(p, alpha, row_out_offsets, offsets, payload, qs);
                patch_prefix_exceptions(exceptions.as_deref(), p, row_out_offsets, out);
                return;
            }
            decode_prefix_general(simd, p, row_out_offsets, residuals, num_rows, out);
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
        ) if num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_skeleton_entry(
                    p,
                    alpha,
                    skeleton,
                    row_out_offsets,
                    offsets.as_deref(),
                    payload,
                    qs,
                );
                patch_prefix_exceptions(exceptions.as_deref(), p, row_out_offsets, out);
                return;
            }
            decode_prefix_general(simd, p, row_out_offsets, residuals, num_rows, out);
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
        ) if num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_radix64_entry(p, alpha, row_out_offsets, offsets, payload, qs);
                patch_prefix_exceptions(exceptions.as_deref(), p, row_out_offsets, out);
                return;
            }
            decode_prefix_general(simd, p, row_out_offsets, residuals, num_rows, out);
        }

        // PrefixFrame + Raw -> 4-quarter hoisted cursor + raw suffix copy.
        (Some(p), ResidualData::Raw { offsets, payload }) if num_rows >= 32 => {
            if let Some(qs) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_raw_entry(
                    p,
                    row_out_offsets,
                    offsets.as_deref().unwrap_or(row_out_offsets),
                    payload,
                    qs,
                );
                return;
            }
            decode_prefix_general(simd, p, row_out_offsets, residuals, num_rows, out);
        }

        (Some(p), _) => {
            decode_prefix_general(simd, p, row_out_offsets, residuals, num_rows, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_prefix_nibble16_entry(
    prefix: &PrefixFrame,
    alpha: &Alpha16,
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
    alpha: &Alpha16,
    skeleton: &SkeletonTemplate,
    row_out_offsets: &[u32],
    offsets: Option<&[u32]>,
    payload: &[u8],
    qs: [Quarter<'_>; 4],
) {
    let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
    dispatch!(Level::new(), simd => {
        let regs = NibbleSimdRegs::load(simd, alpha);
        let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_4q(
                simd,
                prefix,
                row_out_offsets,
                qs,
                cursor,
                |r, _rlen, rdst| {
                    let (ps, pe) = skel_row_span(offsets, skel_plen, r);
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
    alpha: &Alpha64,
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

#[inline(never)]
fn decode_prefix_raw_entry(
    prefix: &PrefixFrame,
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
/// incremental output cursors (`q.p += row_len(row_out_offsets, r)`).
#[inline(always)]
fn decode_prefix_rows_4q<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    prefix: &PrefixFrame,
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
        let tot0 = row_len(row_out_offsets, i0);
        let plen0 = c0.write_prefix_fast(simd, i0, &mut q0.buf[p0..]);
        decode_res(i0, tot0 - plen0, &mut q0.buf[p0 + plen0..]);
        p0 += tot0;
        i0 += 1;

        let tot1 = row_len(row_out_offsets, i1);
        let plen1 = c1.write_prefix_fast(simd, i1, &mut q1.buf[p1..]);
        decode_res(i1, tot1 - plen1, &mut q1.buf[p1 + plen1..]);
        p1 += tot1;
        i1 += 1;

        let tot2 = row_len(row_out_offsets, i2);
        let plen2 = c2.write_prefix_fast(simd, i2, &mut q2.buf[p2..]);
        decode_res(i2, tot2 - plen2, &mut q2.buf[p2 + plen2..]);
        p2 += tot2;
        i2 += 1;

        let tot3 = row_len(row_out_offsets, i3);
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
            let rlen = row_len(row_out_offsets, r) - plen;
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
    row_out_offsets: &[u32],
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
                let rlen = row_len(row_out_offsets, be) - usize::from(prefix_lens[be]);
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
                let rlen = row_len(row_out_offsets, be) - plen;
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
    row_out_offsets: &[u32],
    range: Range<usize>,
    scratch: &[u8],
    buf: &mut [u8],
    mut p: usize,
) -> usize {
    let mut sp = 0usize;
    for r in range {
        let tot = row_len(row_out_offsets, r);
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
    row_out_offsets: &[u32],
    offsets: &[u32],
    pay: &[u8],
    r: usize,
    buf: &mut [u8],
    p: &mut usize,
) {
    let tot = row_len(row_out_offsets, r);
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
    row_out_offsets: &[u32],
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
        *p0 = stitch_prefix_batch(simd, &mut c, row_out_offsets, r0, s0, b0, *p0);
        *p1 = stitch_prefix_batch(simd, &mut c, row_out_offsets, r1, s1, b1, *p1);
        *p2 = stitch_prefix_batch(simd, &mut c, row_out_offsets, r2, s2, b2, *p2);
        *p3 = stitch_prefix_batch(simd, &mut c, row_out_offsets, r3, s3, b3, *p3);
    });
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
    row_out_offsets: &[u32],
    offsets: &[u32],
    pay: &[u8],
    qs: [Quarter<'_>; 4],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
) {
    with_prefix_decode_scratch(prefix_scratch, |scratch| {
        dispatch!(Level::new(), simd => {
            decode_prefix_sym_batched(
                simd,
                prefix,
                dict,
                row_out_offsets,
                offsets,
                pay,
                qs,
                scratch,
            );
        });
    });
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_prefix_sym_batched<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    dict: &SymDict,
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
        let be0 = next_prefix_batch_end(prefix, row_out_offsets, i0, se0, SCRATCH_LIM);
        let be1 = next_prefix_batch_end(prefix, row_out_offsets, i1, se1, SCRATCH_LIM);
        let be2 = next_prefix_batch_end(prefix, row_out_offsets, i2, se2, SCRATCH_LIM);
        let be3 = next_prefix_batch_end(prefix, row_out_offsets, i3, se3, SCRATCH_LIM);

        if be0 == i0 || be1 == i1 || be2 == i2 || be3 == i3 {
            if be0 == i0 {
                decode_one_prefix_sym_row(
                    simd,
                    prefix,
                    dict,
                    row_out_offsets,
                    offsets,
                    pay,
                    i0,
                    q0.buf,
                    &mut p0,
                );
                i0 += 1;
            }
            if be1 == i1 {
                decode_one_prefix_sym_row(
                    simd,
                    prefix,
                    dict,
                    row_out_offsets,
                    offsets,
                    pay,
                    i1,
                    q1.buf,
                    &mut p1,
                );
                i1 += 1;
            }
            if be2 == i2 {
                decode_one_prefix_sym_row(
                    simd,
                    prefix,
                    dict,
                    row_out_offsets,
                    offsets,
                    pay,
                    i2,
                    q2.buf,
                    &mut p2,
                );
                i2 += 1;
            }
            if be3 == i3 {
                decode_one_prefix_sym_row(
                    simd,
                    prefix,
                    dict,
                    row_out_offsets,
                    offsets,
                    pay,
                    i3,
                    q3.buf,
                    &mut p3,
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
            row_out_offsets,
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
                let rlen = row_len(row_out_offsets, r) - plen;
                decode_sym_tokens(simd, dict, pay, ts, te, &mut buf[local + plen..], rlen);
            }
        }
    }
}

#[inline(always)]
fn decode_prefix_general<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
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
    let skel_plen = match residuals {
        ResidualData::SkeletonNibble16 { skeleton, .. } => {
            usize::from(skeleton.var_len).div_ceil(2)
        }
        _ => 0,
    };
    for r in 0..num_rows {
        let start = row_out_offsets[r] as usize;
        let plen = copy_prefix_simd(simd, prefix, r, &mut out[start..]);
        let rlen = row_len(row_out_offsets, r) - plen;
        if rlen == 0 {
            continue;
        }
        let rdst = &mut out[start + plen..];
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, r);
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
                let (ps, pe) = skel_row_span(offsets.as_deref(), skel_plen, r);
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
