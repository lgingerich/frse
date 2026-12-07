//! Framed (`Direct` / `Stride8Prefix` / `PrefixDictionary`) 4-quarter ILP `fearless_simd` decoders
//! including specialized [`PrefixCursor`] writers and L1-batched two-pass `Prefix + Symbol`.

use std::cell::RefCell;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x32};

use super::super::{
    AnchorTable, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    STRIDE8_ROW_SHIFT, SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use super::split_quarters;
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, Radix64SimdRegisters, RadixExceptions,
    SkeletonSimdRegisters, SkeletonTemplate, decode_nibble16_simd, decode_radix64_simd,
};
use crate::codecs::symbol::{SymbolStream, SymbolTable, SymbolWidth};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::narrow;

const PREFIX_SCRATCH_CAPACITY: usize = 8192;

const _: () = assert!(DECODE_BUFFER_PADDING >= 64);
const _: () = assert!(PREFIX_SCRATCH_CAPACITY > 2 * DECODE_BUFFER_PADDING as usize);

/// Reusable L1-resident 4x8 KB suffix scratch buffer for 2-pass `PrefixFrame + Symbol` decoding.
pub(crate) struct PrefixDecodeScratch {
    buffers: [[u8; PREFIX_SCRATCH_CAPACITY]; 4],
}

/// Lazy allocation slot holding a [`PrefixDecodeScratch`] workspace.
pub(crate) type PrefixDecodeScratchSlot = Option<Box<PrefixDecodeScratch>>;

impl PrefixDecodeScratch {
    pub(crate) fn new() -> Self {
        Self {
            buffers: [[0u8; PREFIX_SCRATCH_CAPACITY]; 4],
        }
    }
}

thread_local! {
    /// Lazily allocated, releasable per-thread L1-resident 4x8 KB suffix scratch buffer.
    static PREFIX_SYM_SCRATCH: RefCell<Option<Box<PrefixDecodeScratch>>> =
        const { RefCell::new(None) };
}

/// Release the current thread's lazily allocated `PrefixFrame + Symbol` decode scratch buffer.
pub(crate) fn release_decode_thread_scratch() {
    PREFIX_SYM_SCRATCH.with(|cell| {
        // `try_borrow_mut` rather than a panicking borrow: if this runs while the scratch is
        // borrowed (e.g. from a drop during unwind), skipping the release avoids a double panic.
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = None;
        }
    });
}

fn with_prefix_decode_scratch(
    explicit: Option<&mut PrefixDecodeScratchSlot>,
    func: impl FnOnce(&mut [[u8; PREFIX_SCRATCH_CAPACITY]; 4]),
) {
    if let Some(slot) = explicit {
        let scratch = slot.get_or_insert_with(|| Box::new(PrefixDecodeScratch::new()));
        func(&mut scratch.buffers);
        return;
    }
    PREFIX_SYM_SCRATCH.with(|cell| {
        let mut guard = cell.try_borrow_mut().expect(
            "no decode path re-enters the thread-local prefix scratch while it is borrowed",
        );
        let scratch = guard.get_or_insert_with(|| Box::new(PrefixDecodeScratch::new()));
        func(&mut scratch.buffers);
    });
}

/// One disjoint output quarter used by 4-quarter ILP decoders.
struct Quarter<'a> {
    rows: Range<u32>,
    /// Block byte offset of `output[0]`.
    output_start: u32,
    output: &'a mut [u8],
}

impl Quarter<'_> {
    #[inline(always)]
    fn rows(&self) -> Range<usize> {
        self.rows.start as usize..self.rows.end as usize
    }

    #[inline(always)]
    const fn output_start(&self) -> usize {
        self.output_start as usize
    }
}

#[inline(always)]
fn make_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    num_rows: usize,
    row_split1: usize,
    row_split2: usize,
    row_split3: usize,
) -> [Quarter<'a>; 4] {
    let (byte_split1, byte_split2, byte_split3) = (
        row_out_offsets[row_split1],
        row_out_offsets[row_split2],
        row_out_offsets[row_split3],
    );
    let (buf0, buf1, buf2, buf3) = split_quarters(
        out,
        byte_split1 as usize,
        byte_split2 as usize,
        byte_split3 as usize,
    );
    // Row indices index `row_out_offsets` (one entry per row plus one), so they fit a `u32`.
    let (row_split1, row_split2, row_split3, num_rows): (u32, u32, u32, u32) = (
        narrow(row_split1),
        narrow(row_split2),
        narrow(row_split3),
        narrow(num_rows),
    );
    [
        Quarter {
            rows: 0..row_split1,
            output_start: 0,
            output: buf0,
        },
        Quarter {
            rows: row_split1..row_split2,
            output_start: byte_split1,
            output: buf1,
        },
        Quarter {
            rows: row_split2..row_split3,
            output_start: byte_split2,
            output: buf2,
        },
        Quarter {
            rows: row_split3..num_rows,
            output_start: byte_split3,
            output: buf3,
        },
    ]
}

/// Interleave per-row decoding across four disjoint output quarters for 4-way memory-level ILP.
#[inline(always)]
fn run_four_quarter_rows(
    [quarter0, quarter1, quarter2, quarter3]: [Quarter<'_>; 4],
    mut decode_row: impl FnMut(usize, usize, &mut [u8]),
) {
    let (mut row0, mut row1, mut row2, mut row3) = (
        quarter0.rows().start,
        quarter1.rows().start,
        quarter2.rows().start,
        quarter3.rows().start,
    );
    while row0 < quarter0.rows().end
        && row1 < quarter1.rows().end
        && row2 < quarter2.rows().end
        && row3 < quarter3.rows().end
    {
        decode_row(row0, quarter0.output_start(), quarter0.output);
        decode_row(row1, quarter1.output_start(), quarter1.output);
        decode_row(row2, quarter2.output_start(), quarter2.output);
        decode_row(row3, quarter3.output_start(), quarter3.output);
        row0 += 1;
        row1 += 1;
        row2 += 1;
        row3 += 1;
    }
    for (range, output_start, buf) in [
        (
            row0..quarter0.rows().end,
            quarter0.output_start(),
            quarter0.output,
        ),
        (
            row1..quarter1.rows().end,
            quarter1.output_start(),
            quarter1.output,
        ),
        (
            row2..quarter2.rows().end,
            quarter2.output_start(),
            quarter2.output,
        ),
        (
            row3..quarter3.rows().end,
            quarter3.output_start(),
            quarter3.output,
        ),
    ] {
        for row_idx in range {
            decode_row(row_idx, output_start, buf);
        }
    }
}

/// Run a `Direct` per-row decoder across 4 quarters when `num_rows >= 32`, or linearly otherwise.
#[inline(always)]
fn run_direct_rows_four_quarter(
    out: &mut [u8],
    row_out_offsets: &[u32],
    num_rows: usize,
    mut decode_row: impl FnMut(usize, &mut [u8]),
) {
    if num_rows >= 32 {
        let quarters = make_quarters(
            out,
            row_out_offsets,
            num_rows,
            num_rows / 4,
            num_rows / 2,
            (num_rows * 3) / 4,
        );
        run_four_quarter_rows(quarters, |row_idx, output_start, quarter_dst| {
            let local = row_out_offsets[row_idx] as usize - output_start;
            decode_row(row_idx, &mut quarter_dst[local..]);
        });
    } else {
        for (row_idx, &offset) in row_out_offsets.iter().enumerate().take(num_rows) {
            decode_row(row_idx, &mut out[offset as usize..]);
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
    if let Some(exc_table) = exceptions {
        for (row_idx, raw) in exc_table.iter() {
            let start = row_out_offsets[row_idx] as usize;
            out[start..start + raw.len()].copy_from_slice(raw);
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
    if let Some(exc_table) = exceptions {
        for (row_idx, raw) in exc_table.iter() {
            let start = row_out_offsets[row_idx] as usize + prefix.prefix_len(row_idx);
            out[start..start + raw.len()].copy_from_slice(raw);
        }
    }
}

/// Largest row index `safe_end` in `start..=end` such that decoding every row in `start..safe_end`
/// leaves at least `pad` bytes of scratch slack past `row_out_offsets[safe_end] - base` in `buf`.
#[inline(always)]
fn safe_quarter_end(
    row_out_offsets: &[u32],
    start: usize,
    end: usize,
    output_start: usize,
    buf_len: usize,
    pad: usize,
) -> usize {
    if buf_len < pad {
        return start;
    }
    let limit = buf_len - pad;
    let mut safe_end = end;
    while safe_end > start && row_out_offsets[safe_end] as usize - output_start > limit {
        safe_end -= 1;
    }
    safe_end
}

/// Split `out` into four 8-row-aligned quarters for prefix-framed 4-quarter ILP decoders.
#[inline(always)]
fn make_prefix_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    num_rows: usize,
) -> Option<[Quarter<'a>; 4]> {
    let split1 = (num_rows / 4) & !7;
    let split2 = (num_rows / 2) & !7;
    let split3 = ((num_rows * 3) / 4) & !7;
    if split1 > 0 && split2 > split1 && split3 > split2 && split3 < num_rows {
        Some(make_quarters(
            out,
            row_out_offsets,
            num_rows,
            split1,
            split2,
            split3,
        ))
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
    let total_tokens = offsets[num_rows] as usize;
    if total_tokens >= 64 {
        let split1 = offsets.partition_point(|&offset| (offset as usize) < total_tokens / 4) & !7;
        let split2 = offsets.partition_point(|&offset| (offset as usize) < total_tokens / 2) & !7;
        let split3 =
            offsets.partition_point(|&offset| (offset as usize) < total_tokens * 3 / 4) & !7;
        if split1 > 0 && split2 > split1 && split3 > split2 && split3 < num_rows {
            return Some(make_quarters(
                out,
                row_out_offsets,
                num_rows,
                split1,
                split2,
                split3,
            ));
        }
    }
    make_prefix_quarters(out, row_out_offsets, num_rows)
}

/// Zero-cost prefix writer specialized once outside hot loops by `(PrefixIndex, max_len <= 32)`.
///
/// Caller guarantees `dst.len() >= row_len + 64` (provided by [`safe_quarter_end`]) and
/// `anchors.data` has `+64B` tail padding.
pub(super) trait PrefixCursor<S: Simd>: Clone {
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize;
}

/// `Stride8Prefix` cursor for `anchors.max_len <= 32`: caches one `u8x32` anchor per 8 rows.
#[derive(Clone)]
pub(super) struct Stride8Cursor32<'a, S: Simd> {
    anchors: &'a AnchorTable,
    prefix_lens: &'a [u16],
    /// Stride-8 group whose anchor is cached in `anchor_vec`.
    current_group: u32,
    anchor_vec: u8x32<S>,
}

impl<'a, S: Simd> Stride8Cursor32<'a, S> {
    /// Caches group 0 up front, so there is no "nothing cached" state. Anchor data always ends
    /// with `DECODE_BUFFER_PADDING` bytes, so the load is in bounds even for an empty table.
    #[inline(always)]
    pub(super) fn new(simd: S, anchors: &'a AnchorTable, prefix_lens: &'a [u16]) -> Self {
        let anchor_offset = anchors.offsets[0] as usize;
        Self {
            anchors,
            prefix_lens,
            current_group: 0,
            anchor_vec: u8x32::from_slice(simd, &anchors.data[anchor_offset..anchor_offset + 32]),
        }
    }
}

impl<S: Simd> PrefixCursor<S> for Stride8Cursor32<'_, S> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let group_idx = row >> STRIDE8_ROW_SHIFT;
        if group_idx != self.current_group as usize {
            self.current_group = narrow(group_idx);
            let anchor_offset = self.anchors.offsets[group_idx] as usize;
            self.anchor_vec =
                u8x32::from_slice(simd, &self.anchors.data[anchor_offset..anchor_offset + 32]);
        }
        self.anchor_vec.store_slice(&mut dst[..32]);
        usize::from(self.prefix_lens[row])
    }
}

/// `Stride8Prefix` cursor for `anchors.max_len > 32`: caches first 64B and `anchor_offset` per 8 rows.
#[derive(Clone)]
pub(super) struct Stride8CursorGeneral<'a, S: Simd> {
    anchors: &'a AnchorTable,
    prefix_lens: &'a [u16],
    /// Stride-8 group whose anchor is cached below.
    current_group: u32,
    /// `anchors.offsets[current_group]`.
    anchor_offset: u32,
    anchor_vec0: u8x32<S>,
    anchor_vec1: u8x32<S>,
}

impl<'a, S: Simd> Stride8CursorGeneral<'a, S> {
    /// Caches group 0 up front, so there is no "nothing cached" state. Anchor data always ends
    /// with `DECODE_BUFFER_PADDING` (64) bytes, so the loads are in bounds even for an empty table.
    #[inline(always)]
    pub(super) fn new(simd: S, anchors: &'a AnchorTable, prefix_lens: &'a [u16]) -> Self {
        let anchor_offset = anchors.offsets[0];
        let offset = anchor_offset as usize;
        Self {
            anchors,
            prefix_lens,
            current_group: 0,
            anchor_offset,
            anchor_vec0: u8x32::from_slice(simd, &anchors.data[offset..offset + 32]),
            anchor_vec1: u8x32::from_slice(simd, &anchors.data[offset + 32..offset + 64]),
        }
    }
}

impl<S: Simd> PrefixCursor<S> for Stride8CursorGeneral<'_, S> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let group_idx = row >> STRIDE8_ROW_SHIFT;
        if group_idx != self.current_group as usize {
            self.current_group = narrow(group_idx);
            self.anchor_offset = self.anchors.offsets[group_idx];
            let offset = self.anchor_offset as usize;
            self.anchor_vec0 = u8x32::from_slice(simd, &self.anchors.data[offset..offset + 32]);
            self.anchor_vec1 =
                u8x32::from_slice(simd, &self.anchors.data[offset + 32..offset + 64]);
        }
        let prefix_len = usize::from(self.prefix_lens[row]);
        if prefix_len <= 64 {
            self.anchor_vec0.store_slice(&mut dst[..32]);
            if prefix_len > 32 {
                self.anchor_vec1.store_slice(&mut dst[32..64]);
            }
        } else {
            dst[..prefix_len].copy_from_slice(
                &self.anchors.data
                    [self.anchor_offset as usize..self.anchor_offset as usize + prefix_len],
            );
        }
        prefix_len
    }
}

/// `PrefixDictionary` cursor for `anchors.max_len <= 32`: single branchless 32B SIMD copy.
#[derive(Clone)]
pub(super) struct PrefixDictionaryCursor32<'a> {
    anchors: &'a AnchorTable,
    row_anchors: &'a [u8],
}

impl<'a> PrefixDictionaryCursor32<'a> {
    #[inline(always)]
    pub(super) fn new(anchors: &'a AnchorTable, row_anchors: &'a [u8]) -> Self {
        Self {
            anchors,
            row_anchors,
        }
    }
}

impl<S: Simd> PrefixCursor<S> for PrefixDictionaryCursor32<'_> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let anchor_id = usize::from(self.row_anchors[row]);
        let offset = self.anchors.offsets[anchor_id] as usize;
        let prefix_len = self.anchors.offsets[anchor_id + 1] as usize - offset;
        u8x32::from_slice(simd, &self.anchors.data[offset..offset + 32])
            .store_slice(&mut dst[..32]);
        prefix_len
    }
}

/// `PrefixDictionary` cursor for `anchors.max_len > 32`: SIMD fast path up to 64B, slice copy beyond.
#[derive(Clone)]
pub(super) struct PrefixDictionaryCursorGeneral<'a> {
    anchors: &'a AnchorTable,
    row_anchors: &'a [u8],
}

impl<'a> PrefixDictionaryCursorGeneral<'a> {
    #[inline(always)]
    pub(super) fn new(anchors: &'a AnchorTable, row_anchors: &'a [u8]) -> Self {
        Self {
            anchors,
            row_anchors,
        }
    }
}

impl<S: Simd> PrefixCursor<S> for PrefixDictionaryCursorGeneral<'_> {
    #[inline(always)]
    fn write_prefix_fast(&mut self, simd: S, row: usize, dst: &mut [u8]) -> usize {
        let anchor_id = usize::from(self.row_anchors[row]);
        let offset = self.anchors.offsets[anchor_id] as usize;
        let prefix_len = self.anchors.offsets[anchor_id + 1] as usize - offset;
        if prefix_len <= 64 {
            u8x32::from_slice(simd, &self.anchors.data[offset..offset + 32])
                .store_slice(&mut dst[..32]);
            if prefix_len > 32 {
                u8x32::from_slice(simd, &self.anchors.data[offset + 32..offset + 64])
                    .store_slice(&mut dst[32..64]);
            }
        } else {
            dst[..prefix_len].copy_from_slice(&self.anchors.data[offset..offset + prefix_len]);
        }
        prefix_len
    }
}

/// Dispatch a [`PrefixFrame`] to its specialized [`PrefixCursor`] once outside hot loops.
macro_rules! dispatch_prefix_cursor {
    ($simd:expr, $prefix:expr, |$cursor:ident| $body:expr) => {
        match &$prefix.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                if $prefix.anchors.max_len <= 32 {
                    let $cursor = Stride8Cursor32::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                } else {
                    let $cursor = Stride8CursorGeneral::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                }
            }
            PrefixIndex::Dictionary { row_anchors } => {
                if $prefix.anchors.max_len <= 32 {
                    let $cursor = PrefixDictionaryCursor32::new(&$prefix.anchors, row_anchors);
                    $body
                } else {
                    let $cursor = PrefixDictionaryCursorGeneral::new(&$prefix.anchors, row_anchors);
                    $body
                }
            }
        }
    };
}
pub(super) use dispatch_prefix_cursor;

/// Decode a `BlockData::Framed` block, performing at most one SIMD runtime dispatch per call.
pub(super) fn decode_framed(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    total_raw_bytes: usize,
    out: &mut [u8],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
) {
    match prefix {
        None => decode_framed_direct(row_out_offsets, residuals, num_rows, total_raw_bytes, out),
        Some(frame) => decode_framed_prefix(
            frame,
            row_out_offsets,
            residuals,
            num_rows,
            out,
            prefix_scratch,
        ),
    }
}

/// Decode a `Direct` framed block (no prefix frame) across all residual codecs.
fn decode_framed_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    total_raw_bytes: usize,
    out: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw { offsets, payload } => {
            assert!(
                offsets.is_none(),
                "Direct Raw rows are stored back to back, so row_out_offsets index the payload"
            );
            out[..total_raw_bytes].copy_from_slice(&payload[..total_raw_bytes]);
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => decode_direct_symbol(
            symbol_table,
            row_out_offsets,
            token_offsets,
            payload,
            num_rows,
            out,
        ),
        ResidualData::Radix(RadixResidual::Nibble16(PackedResidual {
            alphabet,
            offsets,
            payload,
            exceptions,
        })) => {
            dispatch!(Level::new(), simd => {
                let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
                run_direct_rows_four_quarter(out, row_out_offsets, num_rows, |row_idx, dst| {
                    let (packed_start, packed_end) =
                        (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                    if packed_start < packed_end {
                        let len = row_len(row_out_offsets, row_idx);
                        decode_nibble16_simd(
                            simd,
                            &payload[packed_start..],
                            len,
                            nibble_regs,
                            alphabet,
                            dst,
                        );
                    }
                });
            });
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }
        ResidualData::Radix(RadixResidual::SkeletonNibble16(SkeletonResidual {
            alphabet,
            skeleton,
            offsets,
            payload,
            exceptions,
        })) => {
            let skeleton_packed_len = usize::from(skeleton.variable_len).div_ceil(2);
            let total_len = usize::from(skeleton.total_len);
            let offsets_ref = offsets.as_deref();
            dispatch!(Level::new(), simd => {
                let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
                let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
                run_direct_rows_four_quarter(out, row_out_offsets, num_rows, |row_idx, dst| {
                    let (packed_start, packed_end) =
                        skeleton_row_span(offsets_ref, skeleton_packed_len, row_idx);
                    if packed_start < packed_end {
                        skeleton.decode_row_simd(
                            simd,
                            &payload[packed_start..],
                            nibble_regs,
                            skeleton_regs,
                            alphabet,
                            dst,
                        );
                    } else if skeleton_packed_len == 0
                        && row_len(row_out_offsets, row_idx) == total_len
                    {
                        dst[..total_len].copy_from_slice(&skeleton.template_bytes[..total_len]);
                    }
                });
            });
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }
        ResidualData::Radix(RadixResidual::Radix64(PackedResidual {
            alphabet,
            offsets,
            payload,
            exceptions,
        })) => {
            dispatch!(Level::new(), simd => {
                let radix64_regs = Radix64SimdRegisters::load(simd, alphabet);
                run_direct_rows_four_quarter(out, row_out_offsets, num_rows, |row_idx, dst| {
                    let (packed_start, packed_end) =
                        (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                    if packed_start < packed_end {
                        let len = row_len(row_out_offsets, row_idx);
                        decode_radix64_simd(
                            simd,
                            &payload[packed_start..],
                            packed_end - packed_start,
                            len,
                            radix64_regs,
                            alphabet,
                            dst,
                        );
                    }
                });
            });
            patch_direct_exceptions(exceptions.as_deref(), row_out_offsets, out);
        }
    }
}

fn decode_direct_symbol(
    symbol_table: &SymbolTable,
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        if num_rows >= 16 {
            let (split1, split2, split3) = (num_rows / 4, num_rows / 2, (num_rows * 3) / 4);
            let (quarter0, quarter1, quarter2, quarter3) = split_quarters(
                out,
                row_out_offsets[split1] as usize,
                row_out_offsets[split2] as usize,
                row_out_offsets[split3] as usize,
            );
            match symbol_table.width {
                SymbolWidth::U8 => {
                    symbol_table.decode_four_quarter_u8(
                        simd,
                        [
                            (&payload[0..offsets[split1] as usize], quarter0),
                            (
                                &payload[offsets[split1] as usize..offsets[split2] as usize],
                                quarter1,
                            ),
                            (
                                &payload[offsets[split2] as usize..offsets[split3] as usize],
                                quarter2,
                            ),
                            (
                                &payload[offsets[split3] as usize..offsets[num_rows] as usize],
                                quarter3,
                            ),
                        ],
                    );
                }
                SymbolWidth::U12 => {
                    symbol_table.decode_four_quarter_u12(
                        simd,
                        payload,
                        [
                            (0..offsets[split1] as usize, quarter0),
                            (offsets[split1] as usize..offsets[split2] as usize, quarter1),
                            (offsets[split2] as usize..offsets[split3] as usize, quarter2),
                            (
                                offsets[split3] as usize..offsets[num_rows] as usize,
                                quarter3,
                            ),
                        ],
                    );
                }
            }
            return;
        }
        for row_idx in 0..num_rows {
            let out_start = row_out_offsets[row_idx] as usize;
            let token_start = offsets[row_idx] as usize;
            let token_end = offsets[row_idx + 1] as usize;
            if token_start != token_end {
                decode_symbol_tokens(
                    simd,
                    symbol_table,
                    payload,
                    token_start,
                    token_end,
                    &mut out[out_start..],
                    row_len(row_out_offsets, row_idx),
                );
            }
        }
    });
}

/// Decode a `PrefixFrame` (`Stride8Prefix` / `PrefixDictionary`) block across all residual codecs.
fn decode_framed_prefix(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    out: &mut [u8],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
) {
    if num_rows < 32 {
        decode_prefix_general_entry(prefix, row_out_offsets, residuals, num_rows, out);
        return;
    }
    match residuals {
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            if let Some(quarters) =
                make_token_balanced_prefix_quarters(out, row_out_offsets, token_offsets, num_rows)
            {
                decode_prefix_symbol_batched_entry(
                    prefix,
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    row_out_offsets,
                    quarters,
                    prefix_scratch,
                );
                return;
            }
        }
        ResidualData::Radix(RadixResidual::Nibble16(PackedResidual {
            alphabet,
            offsets,
            payload,
            exceptions,
        })) => {
            if let Some(quarters) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_nibble16_entry(
                    prefix,
                    alphabet,
                    row_out_offsets,
                    offsets,
                    payload,
                    quarters,
                );
                patch_prefix_exceptions(exceptions.as_deref(), prefix, row_out_offsets, out);
                return;
            }
        }
        ResidualData::Radix(RadixResidual::SkeletonNibble16(SkeletonResidual {
            alphabet,
            skeleton,
            offsets,
            payload,
            exceptions,
        })) => {
            if let Some(quarters) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_skeleton_entry(
                    prefix,
                    alphabet,
                    skeleton,
                    row_out_offsets,
                    offsets.as_deref(),
                    payload,
                    quarters,
                );
                patch_prefix_exceptions(exceptions.as_deref(), prefix, row_out_offsets, out);
                return;
            }
        }
        ResidualData::Radix(RadixResidual::Radix64(PackedResidual {
            alphabet,
            offsets,
            payload,
            exceptions,
        })) => {
            if let Some(quarters) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_radix64_entry(
                    prefix,
                    alphabet,
                    row_out_offsets,
                    offsets,
                    payload,
                    quarters,
                );
                patch_prefix_exceptions(exceptions.as_deref(), prefix, row_out_offsets, out);
                return;
            }
        }
        ResidualData::Raw { offsets, payload } => {
            if let Some(quarters) = make_prefix_quarters(out, row_out_offsets, num_rows) {
                decode_prefix_raw_entry(
                    prefix,
                    row_out_offsets,
                    offsets.as_deref().expect(
                        "a prefix frame strips row bytes, so Raw residuals carry their own offsets",
                    ),
                    payload,
                    quarters,
                );
                return;
            }
        }
        ResidualData::Empty => {}
    }
    decode_prefix_general_entry(prefix, row_out_offsets, residuals, num_rows, out);
}

#[inline(never)]
fn decode_prefix_nibble16_entry(
    prefix: &PrefixFrame,
    alphabet: &Alphabet16,
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    quarters: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_four_quarter(
                simd,
                prefix,
                row_out_offsets,
                quarters,
                cursor,
                |row_idx, residual_len, residual_dst| {
                    let (packed_start, packed_end) =
                        (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                    if packed_start < packed_end {
                        decode_nibble16_simd(
                            simd,
                            &payload[packed_start..],
                            residual_len,
                            nibble_regs,
                            alphabet,
                            residual_dst,
                        );
                    }
                },
            );
        });
    });
}

#[inline(never)]
fn decode_prefix_skeleton_entry(
    prefix: &PrefixFrame,
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
    row_out_offsets: &[u32],
    offsets: Option<&[u32]>,
    payload: &[u8],
    quarters: [Quarter<'_>; 4],
) {
    let skeleton_packed_len = usize::from(skeleton.variable_len).div_ceil(2);
    let total_len = usize::from(skeleton.total_len);
    dispatch!(Level::new(), simd => {
        let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
        let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_four_quarter(
                simd,
                prefix,
                row_out_offsets,
                quarters,
                cursor,
                |row_idx, residual_len, residual_dst| {
                    let (packed_start, packed_end) =
                        skeleton_row_span(offsets, skeleton_packed_len, row_idx);
                    if packed_start < packed_end {
                        skeleton.decode_row_simd(
                            simd,
                            &payload[packed_start..],
                            nibble_regs,
                            skeleton_regs,
                            alphabet,
                            residual_dst,
                        );
                    } else if skeleton_packed_len == 0 && residual_len == total_len {
                        residual_dst[..total_len]
                            .copy_from_slice(&skeleton.template_bytes[..total_len]);
                    }
                },
            );
        });
    });
}

#[inline(never)]
fn decode_prefix_radix64_entry(
    prefix: &PrefixFrame,
    alphabet: &Alphabet64,
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    quarters: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        let radix64_regs = Radix64SimdRegisters::load(simd, alphabet);
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_four_quarter(
                simd,
                prefix,
                row_out_offsets,
                quarters,
                cursor,
                |row_idx, residual_len, residual_dst| {
                    let (packed_start, packed_end) =
                        (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                    if packed_start < packed_end {
                        decode_radix64_simd(
                            simd,
                            &payload[packed_start..],
                            packed_end - packed_start,
                            residual_len,
                            radix64_regs,
                            alphabet,
                            residual_dst,
                        );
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
    quarters: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        dispatch_prefix_cursor!(simd, prefix, |cursor| {
            decode_prefix_rows_four_quarter(
                simd,
                prefix,
                row_out_offsets,
                quarters,
                cursor,
                |row_idx, residual_len, residual_dst| {
                    if residual_len > 0 {
                        let packed_start = offsets[row_idx] as usize;
                        residual_dst[..residual_len]
                            .copy_from_slice(&payload[packed_start..packed_start + residual_len]);
                    }
                },
            );
        });
    });
}

/// 4-quarter row-interleaved prefix + residual decoder with hoisted [`PrefixCursor`] and
/// incremental output cursors (`pos += row_len(row_out_offsets, row_idx)`).
#[inline(always)]
fn decode_prefix_rows_four_quarter<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    [quarter0, quarter1, quarter2, quarter3]: [Quarter<'_>; 4],
    cursor: C,
    mut decode_residual: impl FnMut(usize, usize, &mut [u8]),
) {
    let safe_end0 = safe_quarter_end(
        row_out_offsets,
        quarter0.rows().start,
        quarter0.rows().end,
        quarter0.output_start(),
        quarter0.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );
    let safe_end1 = safe_quarter_end(
        row_out_offsets,
        quarter1.rows().start,
        quarter1.rows().end,
        quarter1.output_start(),
        quarter1.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );
    let safe_end2 = safe_quarter_end(
        row_out_offsets,
        quarter2.rows().start,
        quarter2.rows().end,
        quarter2.output_start(),
        quarter2.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );
    let safe_end3 = safe_quarter_end(
        row_out_offsets,
        quarter3.rows().start,
        quarter3.rows().end,
        quarter3.output_start(),
        quarter3.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );

    let (mut cur0, mut cur1, mut cur2, mut cur3) =
        (cursor.clone(), cursor.clone(), cursor.clone(), cursor);
    let (mut row0, mut row1, mut row2, mut row3) = (
        quarter0.rows().start,
        quarter1.rows().start,
        quarter2.rows().start,
        quarter3.rows().start,
    );
    let (mut pos0, mut pos1, mut pos2, mut pos3) = (0usize, 0usize, 0usize, 0usize);

    while row0 < safe_end0 && row1 < safe_end1 && row2 < safe_end2 && row3 < safe_end3 {
        let total0 = row_len(row_out_offsets, row0);
        let prefix_len0 = cur0.write_prefix_fast(simd, row0, &mut quarter0.output[pos0..]);
        decode_residual(
            row0,
            total0 - prefix_len0,
            &mut quarter0.output[pos0 + prefix_len0..],
        );
        pos0 += total0;
        row0 += 1;

        let total1 = row_len(row_out_offsets, row1);
        let prefix_len1 = cur1.write_prefix_fast(simd, row1, &mut quarter1.output[pos1..]);
        decode_residual(
            row1,
            total1 - prefix_len1,
            &mut quarter1.output[pos1 + prefix_len1..],
        );
        pos1 += total1;
        row1 += 1;

        let total2 = row_len(row_out_offsets, row2);
        let prefix_len2 = cur2.write_prefix_fast(simd, row2, &mut quarter2.output[pos2..]);
        decode_residual(
            row2,
            total2 - prefix_len2,
            &mut quarter2.output[pos2 + prefix_len2..],
        );
        pos2 += total2;
        row2 += 1;

        let total3 = row_len(row_out_offsets, row3);
        let prefix_len3 = cur3.write_prefix_fast(simd, row3, &mut quarter3.output[pos3..]);
        decode_residual(
            row3,
            total3 - prefix_len3,
            &mut quarter3.output[pos3 + prefix_len3..],
        );
        pos3 += total3;
        row3 += 1;
    }

    // Hand-off: the tail loops restart each quarter from `row_out_offsets`, so the incremental
    // cursors must agree with it.
    assert_quarter_handoff(
        row_out_offsets,
        [(row0, pos0), (row1, pos1), (row2, pos2), (row3, pos3)],
        [
            quarter0.output_start(),
            quarter1.output_start(),
            quarter2.output_start(),
            quarter3.output_start(),
        ],
    );

    for (range, output_start, buf) in [
        (
            row0..quarter0.rows().end,
            quarter0.output_start(),
            quarter0.output,
        ),
        (
            row1..quarter1.rows().end,
            quarter1.output_start(),
            quarter1.output,
        ),
        (
            row2..quarter2.rows().end,
            quarter2.output_start(),
            quarter2.output,
        ),
        (
            row3..quarter3.rows().end,
            quarter3.output_start(),
            quarter3.output,
        ),
    ] {
        for row_idx in range {
            let local = row_out_offsets[row_idx] as usize - output_start;
            let prefix_len = copy_prefix_simd(simd, prefix, row_idx, &mut buf[local..]);
            let residual_len = row_len(row_out_offsets, row_idx) - prefix_len;
            if residual_len > 0 {
                decode_residual(row_idx, residual_len, &mut buf[local + prefix_len..]);
            }
        }
    }
}

/// Find the largest batch end `batch_end` in `start..=end` whose total residual byte length fits
/// within `max_residual_bytes` (capped at `BATCH_ROWS_MAX` rows so empty-suffix batches stay
/// bounded).
#[inline(always)]
fn next_prefix_batch_end(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    start: usize,
    end: usize,
    max_residual_bytes: usize,
) -> usize {
    const BATCH_ROWS_MAX: usize = 1024;
    assert!(start < end, "callers only batch while rows remain");
    let limit = end.min(start + BATCH_ROWS_MAX);
    let mut accumulated = 0usize;
    let mut batch_end = start;
    match &prefix.index {
        PrefixIndex::Stride8 { prefix_lens } => {
            while batch_end < limit {
                let residual_len =
                    row_len(row_out_offsets, batch_end) - usize::from(prefix_lens[batch_end]);
                if accumulated + residual_len > max_residual_bytes {
                    break;
                }
                accumulated += residual_len;
                batch_end += 1;
            }
        }
        PrefixIndex::Dictionary { row_anchors } => {
            let anchor_offsets = &prefix.anchors.offsets;
            while batch_end < limit {
                let anchor_id = usize::from(row_anchors[batch_end]);
                let prefix_len =
                    (anchor_offsets[anchor_id + 1] - anchor_offsets[anchor_id]) as usize;
                let residual_len = row_len(row_out_offsets, batch_end) - prefix_len;
                if accumulated + residual_len > max_residual_bytes {
                    break;
                }
                accumulated += residual_len;
                batch_end += 1;
            }
        }
    }
    assert!(batch_end >= start, "a batch never ends before it starts");
    assert!(
        batch_end <= limit,
        "a batch stays inside the safe quarter range"
    );
    batch_end
}

/// Assert each quarter's incremental output cursor `pos` matches its row's offset in
/// `row_out_offsets` (relative to the quarter's `base`) where the 4-way loop hands over to the
/// tail loop.
#[inline(always)]
fn assert_quarter_handoff(
    row_out_offsets: &[u32],
    cursors: [(usize, usize); 4],
    bases: [usize; 4],
) {
    for ((row, pos), output_start) in cursors.into_iter().zip(bases) {
        assert_eq!(
            pos,
            row_out_offsets[row] as usize - output_start,
            "a quarter's output cursor tracks row_out_offsets"
        );
    }
}

/// Stitch a batch of rows for one quarter: write hoisted cached prefixes and copy L1-hot decoded
/// suffixes from `scratch` into `buf` starting at `out_pos`.
#[inline(always)]
fn stitch_prefix_batch<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    cursor: &mut C,
    row_out_offsets: &[u32],
    range: Range<usize>,
    scratch: &[u8],
    buf: &mut [u8],
    mut out_pos: usize,
) -> usize {
    let mut scratch_pos = 0usize;
    for row_idx in range {
        let total_row_len = row_len(row_out_offsets, row_idx);
        let prefix_len = cursor.write_prefix_fast(simd, row_idx, &mut buf[out_pos..]);
        let residual_len = total_row_len - prefix_len;
        if residual_len > 0 {
            let dst = &mut buf[out_pos + prefix_len..];
            if residual_len <= 32 {
                u8x32::from_slice(simd, &scratch[scratch_pos..scratch_pos + 32])
                    .store_slice(&mut dst[..32]);
            } else if residual_len <= 64 {
                u8x32::from_slice(simd, &scratch[scratch_pos..scratch_pos + 32])
                    .store_slice(&mut dst[..32]);
                u8x32::from_slice(simd, &scratch[scratch_pos + 32..scratch_pos + 64])
                    .store_slice(&mut dst[32..64]);
            } else {
                dst[..residual_len]
                    .copy_from_slice(&scratch[scratch_pos..scratch_pos + residual_len]);
            }
            scratch_pos += residual_len;
        }
        out_pos += total_row_len;
    }
    out_pos
}

#[inline(always)]
fn decode_one_prefix_symbol_row<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    row_idx: usize,
    buf: &mut [u8],
    out_pos: &mut usize,
) {
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;
    let total_row_len = row_len(row_out_offsets, row_idx);
    let prefix_len = copy_prefix_simd(simd, prefix, row_idx, &mut buf[*out_pos..]);
    let (token_start, token_end) = (
        token_offsets[row_idx] as usize,
        token_offsets[row_idx + 1] as usize,
    );
    if token_start != token_end {
        decode_symbol_tokens(
            simd,
            symbol_table,
            payload,
            token_start,
            token_end,
            &mut buf[*out_pos + prefix_len..],
            total_row_len - prefix_len,
        );
    }
    *out_pos += total_row_len;
}

/// One quarter's Pass 1 symbol-decoded `scratch` and its output `buf` for Pass 2 stitching.
struct StitchQuarter<'a> {
    scratch: &'a [u8],
    buf: &'a mut [u8],
}

/// Dispatch Pass 2 stitching for one quarter batch (`row..batch_end`) by `(PrefixIndex, max_len <= 32)`.
/// Called once per ~100-row batch (~1 ns), avoiding monomorphizing `decode_four_quarter_u12/u8` 4x.
#[inline(always)]
fn stitch_prefix_batch_dispatch<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    [q0, q1, q2, q3]: [StitchQuarter<'_>; 4],
    [rows0, rows1, rows2, rows3]: [Range<usize>; 4],
    [pos0, pos1, pos2, pos3]: [&mut usize; 4],
) {
    dispatch_prefix_cursor!(simd, prefix, |cursor| {
        let mut active_cursor = cursor;
        *pos0 = stitch_prefix_batch(
            simd,
            &mut active_cursor,
            row_out_offsets,
            rows0,
            q0.scratch,
            q0.buf,
            *pos0,
        );
        *pos1 = stitch_prefix_batch(
            simd,
            &mut active_cursor,
            row_out_offsets,
            rows1,
            q1.scratch,
            q1.buf,
            *pos1,
        );
        *pos2 = stitch_prefix_batch(
            simd,
            &mut active_cursor,
            row_out_offsets,
            rows2,
            q2.scratch,
            q2.buf,
            *pos2,
        );
        *pos3 = stitch_prefix_batch(
            simd,
            &mut active_cursor,
            row_out_offsets,
            rows3,
            q3.scratch,
            q3.buf,
            *pos3,
        );
    });
}

/// L1-batched 2-pass 4-quarter SIMD decoder for `PrefixFrame + Symbol` (`U8` and `U12`).
#[inline(never)]
fn decode_prefix_symbol_batched_entry(
    prefix: &PrefixFrame,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    quarters: [Quarter<'_>; 4],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
) {
    with_prefix_decode_scratch(prefix_scratch, |scratch| {
        dispatch!(Level::new(), simd => {
            decode_prefix_symbol_batched(
                simd,
                prefix,
                stream,
                row_out_offsets,
                quarters,
                scratch,
            );
        });
    });
}

// Flat 4-quarter unrolled SIMD batch kernel: keeping all 4 quarter cursors in one function avoids
// borrow/register splitting across the hot 2-pass loop.
#[allow(clippy::too_many_lines)]
#[inline(always)]
fn decode_prefix_symbol_batched<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    [quarter0, quarter1, quarter2, quarter3]: [Quarter<'_>; 4],
    scratch: &mut [[u8; PREFIX_SCRATCH_CAPACITY]; 4],
) {
    const SCRATCH_LIMIT: usize = PREFIX_SCRATCH_CAPACITY - 2 * DECODE_BUFFER_PADDING as usize;
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;

    let safe_end0 = safe_quarter_end(
        row_out_offsets,
        quarter0.rows().start,
        quarter0.rows().end,
        quarter0.output_start(),
        quarter0.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );
    let safe_end1 = safe_quarter_end(
        row_out_offsets,
        quarter1.rows().start,
        quarter1.rows().end,
        quarter1.output_start(),
        quarter1.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );
    let safe_end2 = safe_quarter_end(
        row_out_offsets,
        quarter2.rows().start,
        quarter2.rows().end,
        quarter2.output_start(),
        quarter2.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );
    let safe_end3 = safe_quarter_end(
        row_out_offsets,
        quarter3.rows().start,
        quarter3.rows().end,
        quarter3.output_start(),
        quarter3.output.len(),
        DECODE_BUFFER_PADDING as usize,
    );

    let [scratch0, scratch1, scratch2, scratch3] = scratch;

    let (mut row0, mut row1, mut row2, mut row3) = (
        quarter0.rows().start,
        quarter1.rows().start,
        quarter2.rows().start,
        quarter3.rows().start,
    );
    let (mut pos0, mut pos1, mut pos2, mut pos3) = (0usize, 0usize, 0usize, 0usize);

    while row0 < safe_end0 && row1 < safe_end1 && row2 < safe_end2 && row3 < safe_end3 {
        let batch_end0 =
            next_prefix_batch_end(prefix, row_out_offsets, row0, safe_end0, SCRATCH_LIMIT);
        let batch_end1 =
            next_prefix_batch_end(prefix, row_out_offsets, row1, safe_end1, SCRATCH_LIMIT);
        let batch_end2 =
            next_prefix_batch_end(prefix, row_out_offsets, row2, safe_end2, SCRATCH_LIMIT);
        let batch_end3 =
            next_prefix_batch_end(prefix, row_out_offsets, row3, safe_end3, SCRATCH_LIMIT);

        // Progress: `next_prefix_batch_end` returns `batch_end >= row`, so either some quarter takes
        // the single-row path below or every quarter advances to a `batch_end > row`.
        if batch_end0 == row0 || batch_end1 == row1 || batch_end2 == row2 || batch_end3 == row3 {
            if batch_end0 == row0 {
                decode_one_prefix_symbol_row(
                    simd,
                    prefix,
                    stream,
                    row_out_offsets,
                    row0,
                    quarter0.output,
                    &mut pos0,
                );
                row0 += 1;
            }
            if batch_end1 == row1 {
                decode_one_prefix_symbol_row(
                    simd,
                    prefix,
                    stream,
                    row_out_offsets,
                    row1,
                    quarter1.output,
                    &mut pos1,
                );
                row1 += 1;
            }
            if batch_end2 == row2 {
                decode_one_prefix_symbol_row(
                    simd,
                    prefix,
                    stream,
                    row_out_offsets,
                    row2,
                    quarter2.output,
                    &mut pos2,
                );
                row2 += 1;
            }
            if batch_end3 == row3 {
                decode_one_prefix_symbol_row(
                    simd,
                    prefix,
                    stream,
                    row_out_offsets,
                    row3,
                    quarter3.output,
                    &mut pos3,
                );
                row3 += 1;
            }
            continue;
        }

        let (tok_start0, tok_end0) = (
            token_offsets[row0] as usize,
            token_offsets[batch_end0] as usize,
        );
        let (tok_start1, tok_end1) = (
            token_offsets[row1] as usize,
            token_offsets[batch_end1] as usize,
        );
        let (tok_start2, tok_end2) = (
            token_offsets[row2] as usize,
            token_offsets[batch_end2] as usize,
        );
        let (tok_start3, tok_end3) = (
            token_offsets[row3] as usize,
            token_offsets[batch_end3] as usize,
        );

        match symbol_table.width {
            SymbolWidth::U8 => {
                symbol_table.decode_four_quarter_u8(
                    simd,
                    [
                        (&payload[tok_start0..tok_end0], scratch0),
                        (&payload[tok_start1..tok_end1], scratch1),
                        (&payload[tok_start2..tok_end2], scratch2),
                        (&payload[tok_start3..tok_end3], scratch3),
                    ],
                );
            }
            SymbolWidth::U12 => {
                symbol_table.decode_four_quarter_u12(
                    simd,
                    payload,
                    [
                        (tok_start0..tok_end0, scratch0),
                        (tok_start1..tok_end1, scratch1),
                        (tok_start2..tok_end2, scratch2),
                        (tok_start3..tok_end3, scratch3),
                    ],
                );
            }
        }

        stitch_prefix_batch_dispatch(
            simd,
            prefix,
            row_out_offsets,
            [
                StitchQuarter {
                    scratch: &*scratch0,
                    buf: quarter0.output,
                },
                StitchQuarter {
                    scratch: &*scratch1,
                    buf: quarter1.output,
                },
                StitchQuarter {
                    scratch: &*scratch2,
                    buf: quarter2.output,
                },
                StitchQuarter {
                    scratch: &*scratch3,
                    buf: quarter3.output,
                },
            ],
            [
                row0..batch_end0,
                row1..batch_end1,
                row2..batch_end2,
                row3..batch_end3,
            ],
            [&mut pos0, &mut pos1, &mut pos2, &mut pos3],
        );

        row0 = batch_end0;
        row1 = batch_end1;
        row2 = batch_end2;
        row3 = batch_end3;
    }

    // Hand-off: the tail loops restart each quarter from `row_out_offsets`, so the incremental
    // cursors must agree with it.
    assert_quarter_handoff(
        row_out_offsets,
        [(row0, pos0), (row1, pos1), (row2, pos2), (row3, pos3)],
        [
            quarter0.output_start(),
            quarter1.output_start(),
            quarter2.output_start(),
            quarter3.output_start(),
        ],
    );

    for (range, output_start, buf) in [
        (
            row0..quarter0.rows().end,
            quarter0.output_start(),
            quarter0.output,
        ),
        (
            row1..quarter1.rows().end,
            quarter1.output_start(),
            quarter1.output,
        ),
        (
            row2..quarter2.rows().end,
            quarter2.output_start(),
            quarter2.output,
        ),
        (
            row3..quarter3.rows().end,
            quarter3.output_start(),
            quarter3.output,
        ),
    ] {
        for row_idx in range {
            let local = row_out_offsets[row_idx] as usize - output_start;
            let prefix_len = copy_prefix_simd(simd, prefix, row_idx, &mut buf[local..]);
            let (token_start, token_end) = (
                token_offsets[row_idx] as usize,
                token_offsets[row_idx + 1] as usize,
            );
            if token_start != token_end {
                let residual_len = row_len(row_out_offsets, row_idx) - prefix_len;
                decode_symbol_tokens(
                    simd,
                    symbol_table,
                    payload,
                    token_start,
                    token_end,
                    &mut buf[local + prefix_len..],
                    residual_len,
                );
            }
        }
    }
}

#[inline(never)]
fn decode_prefix_general_entry(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    num_rows: usize,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        decode_prefix_general(simd, prefix, row_out_offsets, residuals, num_rows, out);
    });
    patch_prefix_exceptions(residuals.exceptions(), prefix, row_out_offsets, out);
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
    let radix_regs = match residuals {
        ResidualData::Radix(radix) => Some(radix.load_simd_regs(simd)),
        _ => None,
    };
    for row_idx in 0..num_rows {
        let start = row_out_offsets[row_idx] as usize;
        let prefix_len = copy_prefix_simd(simd, prefix, row_idx, &mut out[start..]);
        let residual_len = row_len(row_out_offsets, row_idx) - prefix_len;
        if residual_len == 0 {
            continue;
        }
        let residual_dst = &mut out[start + prefix_len..];
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                let (packed_start, packed_end) =
                    raw_row_span(offsets.as_deref(), row_out_offsets, row_idx);
                residual_dst[..residual_len].copy_from_slice(&payload[packed_start..packed_end]);
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let (token_start, token_end) = (
                    token_offsets[row_idx] as usize,
                    token_offsets[row_idx + 1] as usize,
                );
                decode_symbol_tokens(
                    simd,
                    symbol_table,
                    payload,
                    token_start,
                    token_end,
                    residual_dst,
                    residual_len,
                );
            }
            ResidualData::Radix(radix) => {
                let regs = radix_regs.expect("registers are preloaded above for every Radix block");
                radix.decode_row_simd(simd, regs, row_idx, residual_len, residual_dst, false);
            }
        }
    }
}

#[inline(always)]
pub(super) fn copy_prefix_simd<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_idx: usize,
    dst: &mut [u8],
) -> usize {
    let (anchor_offset, prefix_len) = prefix.anchor_offset_and_len(row_idx);
    if prefix_len == 0 {
        return 0;
    }
    if prefix_len <= 64 && dst.len() >= 64 {
        u8x32::from_slice(
            simd,
            &prefix.anchors.data[anchor_offset..anchor_offset + 32],
        )
        .store_slice(&mut dst[0..32]);
        if prefix_len > 32 {
            u8x32::from_slice(
                simd,
                &prefix.anchors.data[anchor_offset + 32..anchor_offset + 64],
            )
            .store_slice(&mut dst[32..64]);
        }
    } else {
        dst[..prefix_len]
            .copy_from_slice(&prefix.anchors.data[anchor_offset..anchor_offset + prefix_len]);
    }
    prefix_len
}

#[inline(always)]
pub(super) fn decode_symbol_tokens<S: Simd>(
    simd: S,
    symbol_table: &SymbolTable,
    payload: &[u8],
    token_start: usize,
    token_end: usize,
    dst: &mut [u8],
    residual_len: usize,
) {
    if dst.len() >= residual_len + 16 {
        match symbol_table.width {
            SymbolWidth::U8 => {
                symbol_table.decode_u8_single(simd, &payload[token_start..token_end], dst);
            }
            SymbolWidth::U12 => {
                symbol_table.decode_u12_tokens_simd(simd, payload, token_start, token_end, dst);
            }
        }
    } else {
        match symbol_table.width {
            SymbolWidth::U8 => {
                symbol_table.finish_u8_safe(&payload[token_start..token_end], dst, 0)
            }
            SymbolWidth::U12 => {
                symbol_table.finish_u12_safe(payload, token_start, token_end, dst, 0)
            }
        }
    }
}
