//! Framed (`Direct` / `Stride8Prefix` / `PrefixDictionary`) 4-quarter ILP `fearless_simd` decoders
//! including specialized [`PrefixCursor`] writers and L1-batched two-pass `Prefix + Symbol`.

use std::cell::Cell;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x32};

use super::super::radix_residual::ExceptionRows;
use super::super::{
    AnchorTable, PrefixFrame, PrefixIndex, RadixResidual, ResidualData, STRIDE8_ROW_SHIFT,
    STRIDE8_ROWS, row_len,
};
use super::split_quarters;
use crate::codecs::radix::RadixExceptions;
use crate::codecs::symbol::{SymbolStream, SymbolTable, SymbolWidth};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::narrow;

/// Bytes of each quarter's Pass 1 scratch buffer: four of them (32 KiB) stay resident in a
/// typical L1 data cache between Pass 1 and Pass 2.
const PREFIX_SCRATCH_CAPACITY: usize = 8192;
/// Residual bytes one Pass 1 batch may decode into a quarter's scratch buffer. The
/// `2 * DECODE_BUFFER_PADDING` (128-byte) slack past it keeps the symbol decoders' 128-byte
/// output windows on their fast path up to a batch's last token, and keeps Pass 2's 64-byte
/// stitch loads inside the buffer.
const SCRATCH_LIMIT: usize = PREFIX_SCRATCH_CAPACITY - 2 * DECODE_BUFFER_PADDING as usize;

/// Fewest rows decoded as four interleaved quarters (`Direct` radix and raw, and prefix frames).
/// Prefix quarters split on 8-row `Stride8` boundaries, and this is the smallest count those
/// splits cut into four non-empty quarters; below it a plain row loop is used.
const QUARTER_ROWS_MIN: usize = 4 * STRIDE8_ROWS;
/// Fewest rows decoded as four interleaved quarters for `Direct + Symbol`, which splits at any
/// row. A tuning choice: each symbol row is several tokens of phrase copies, so four rows per
/// quarter already keep four streams busy.
const SYMBOL_QUARTER_ROWS_MIN: usize = 16;
/// Fewest residual tokens for token-balanced prefix quarters (16 per quarter); with fewer, row-
/// count quarters are balanced enough.
const BALANCED_QUARTER_TOKENS_MIN: usize = 64;

const _: () = assert!(DECODE_BUFFER_PADDING >= 64);
const _: () = assert!(PREFIX_SCRATCH_CAPACITY > 2 * DECODE_BUFFER_PADDING as usize);

/// Decode `row_range` of a `BlockData::Framed` block into `out` (starting at byte 0 for
/// `row_range.start`), performing at most one SIMD runtime dispatch per call.
pub(in crate::block) fn decode_framed(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    row_range: Range<usize>,
    out: &mut [u8],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
) {
    assert!(
        row_range.start <= row_range.end && row_range.end < row_out_offsets.len(),
        "row_range must lie within row_out_offsets"
    );
    let base = row_out_offsets[row_range.start] as usize;
    let total = row_out_offsets[row_range.end] as usize - base;
    assert!(
        out.len() >= total,
        "decode_framed requires out to hold at least the range's raw byte total"
    );
    if row_range.is_empty() || total == 0 {
        return;
    }
    match prefix {
        None => decode_framed_direct(row_out_offsets, residuals, row_range, out),
        Some(frame) => decode_framed_prefix(
            frame,
            row_out_offsets,
            residuals,
            row_range,
            out,
            prefix_scratch,
        ),
    }
}

/// Decode `row_range` of a `Direct` framed block (no prefix frame) across all residual codecs.
fn decode_framed_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    row_range: Range<usize>,
    out: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            assert!(
                byte_offsets.is_none(),
                "Direct Raw rows are stored back to back, so row_out_offsets index the payload"
            );
            let base = row_out_offsets[row_range.start] as usize;
            let total_raw_bytes = row_out_offsets[row_range.end] as usize - base;
            out[..total_raw_bytes].copy_from_slice(&payload[base..base + total_raw_bytes]);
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
            row_range,
            out,
        ),
        ResidualData::Radix(radix) => {
            decode_framed_direct_radix(radix, row_out_offsets, row_range.clone(), out);
            patch_direct_exceptions(radix.exceptions(), row_out_offsets, row_range, out);
        }
    }
}

/// Match a [`RadixResidual`] once outside hot loops and bind `$decode_residual` to that variant's
/// `Fn(row_index, residual_len, target)` row decoder (with SIMD registers preloaded and zero
/// per-row enum matching). PFOR exception rows (`packed_start == packed_end`) are left for the
/// caller to patch afterwards.
macro_rules! dispatch_radix_decoder {
    ($simd:expr, $radix:expr, $copy_exception:expr, |$decode_residual:ident| $body:expr) => {
        let copy_exception = $copy_exception;
        match $radix {
            $crate::block::radix_residual::RadixResidual::Nibble16(
                $crate::block::radix_residual::PackedResidual {
                    alphabet,
                    byte_offsets,
                    payload,
                    ..
                },
            ) => {
                let nibble_registers =
                    $crate::codecs::radix::NibbleSimdRegisters::load($simd, alphabet);
                let radix_ref = $radix;
                let $decode_residual =
                    move |row_index: usize, residual_len: usize, target: &mut [u8]| {
                        let (packed_start, packed_end) = (
                            byte_offsets[row_index] as usize,
                            byte_offsets[row_index + 1] as usize,
                        );
                        if packed_start < packed_end {
                            $crate::codecs::radix::decode_nibble16_simd(
                                $simd,
                                &payload[packed_start..],
                                residual_len,
                                nibble_registers,
                                target,
                            );
                        } else {
                            radix_ref.decode_row_simd_unpacked(
                                row_index,
                                residual_len,
                                target,
                                copy_exception,
                            );
                        }
                    };
                $body
            }
            $crate::block::radix_residual::RadixResidual::SkeletonNibble16(
                $crate::block::radix_residual::SkeletonResidual {
                    alphabet,
                    skeleton,
                    byte_offsets,
                    payload,
                    ..
                },
            ) => {
                let nibble_registers =
                    $crate::codecs::radix::NibbleSimdRegisters::load($simd, alphabet);
                let skeleton_registers =
                    $crate::codecs::radix::SkeletonSimdRegisters::load($simd, skeleton);
                let skeleton_packed_len = usize::from(skeleton.variable_len()).div_ceil(2);
                let byte_offsets = byte_offsets.as_deref();
                let radix_ref = $radix;
                let $decode_residual =
                    move |row_index: usize, residual_len: usize, target: &mut [u8]| {
                        let (packed_start, packed_end) = $crate::block::skeleton_row_span(
                            byte_offsets,
                            skeleton_packed_len,
                            row_index,
                        );
                        if packed_start < packed_end {
                            skeleton.decode_row_simd(
                                $simd,
                                &payload[packed_start..],
                                nibble_registers,
                                skeleton_registers,
                                target,
                            );
                        } else {
                            radix_ref.decode_row_simd_unpacked(
                                row_index,
                                residual_len,
                                target,
                                copy_exception,
                            );
                        }
                    };
                $body
            }
            $crate::block::radix_residual::RadixResidual::Radix64(
                $crate::block::radix_residual::PackedResidual {
                    alphabet,
                    byte_offsets,
                    payload,
                    ..
                },
            ) => {
                let radix64_registers =
                    $crate::codecs::radix::Radix64SimdRegisters::load($simd, alphabet);
                let radix_ref = $radix;
                let $decode_residual =
                    move |row_index: usize, residual_len: usize, target: &mut [u8]| {
                        let (packed_start, packed_end) = (
                            byte_offsets[row_index] as usize,
                            byte_offsets[row_index + 1] as usize,
                        );
                        if packed_start < packed_end {
                            $crate::codecs::radix::decode_radix64_simd(
                                payload,
                                packed_start..packed_end,
                                residual_len,
                                radix64_registers,
                                alphabet,
                                target,
                            );
                        } else {
                            radix_ref.decode_row_simd_unpacked(
                                row_index,
                                residual_len,
                                target,
                                copy_exception,
                            );
                        }
                    };
                $body
            }
        }
    };
}

/// Decode `Direct` radix rows in `row_range` (exception rows are patched afterwards).
#[inline(never)]
fn decode_framed_direct_radix(
    radix: &RadixResidual,
    row_out_offsets: &[u32],
    row_range: Range<usize>,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        dispatch_radix_decoder!(simd, radix, ExceptionRows::CallerPatches, |decode_residual| {
            run_direct_rows_four_quarter(out, row_out_offsets, row_range, |row_index, target| {
                decode_residual(row_index, row_len(row_out_offsets, row_index), target);
            });
        });
    });
}

fn direct_symbol_quarter_splits(
    token_offsets: &[u32],
    row_range: &Range<usize>,
) -> (usize, usize, usize) {
    let start = row_range.start;
    let row_count = row_range.len();
    let token_start = token_offsets[start] as usize;
    let total_tokens = token_offsets[row_range.end] as usize - token_start;
    if total_tokens >= BALANCED_QUARTER_TOKENS_MIN {
        let slice = &token_offsets[start..=row_range.end];
        let s1 = start + slice.partition_point(|&t| (t as usize - token_start) < total_tokens / 4);
        let s2 = start + slice.partition_point(|&t| (t as usize - token_start) < total_tokens / 2);
        let s3 =
            start + slice.partition_point(|&t| (t as usize - token_start) < (total_tokens * 3) / 4);
        if start < s1 && s1 < s2 && s2 < s3 && s3 < row_range.end {
            return (s1, s2, s3);
        }
    }
    (
        start + row_count / 4,
        start + row_count / 2,
        start + (row_count * 3) / 4,
    )
}

fn decode_direct_symbol(
    symbol_table: &SymbolTable,
    row_out_offsets: &[u32],
    token_offsets: &[u32],
    payload: &[u8],
    row_range: Range<usize>,
    out: &mut [u8],
) {
    let row_count = row_range.len();
    let start = row_range.start;
    let base = row_out_offsets[start] as usize;
    dispatch!(Level::new(), simd => {
        if row_count >= SYMBOL_QUARTER_ROWS_MIN {
            let (split1, split2, split3) = direct_symbol_quarter_splits(token_offsets, &row_range);
            let (quarter0, quarter1, quarter2, quarter3) = split_quarters(
                out,
                [
                    row_out_offsets[split1] as usize - base,
                    row_out_offsets[split2] as usize - base,
                    row_out_offsets[split3] as usize - base,
                ],
            );
            let (token0, token1, token2, token3, token_end) = (
                token_offsets[start] as usize,
                token_offsets[split1] as usize,
                token_offsets[split2] as usize,
                token_offsets[split3] as usize,
                token_offsets[row_range.end] as usize,
            );
            match symbol_table.width() {
                SymbolWidth::U8 => {
                    symbol_table.decode_four_quarter_u8(
                        simd,
                        [
                            (&payload[token0..token1], quarter0),
                            (&payload[token1..token2], quarter1),
                            (&payload[token2..token3], quarter2),
                            (&payload[token3..token_end], quarter3),
                        ],
                    );
                }
                SymbolWidth::U12 => {
                    symbol_table.decode_four_quarter_u12(
                        simd,
                        payload,
                        [
                            (token0..token1, quarter0),
                            (token1..token2, quarter1),
                            (token2..token3, quarter2),
                            (token3..token_end, quarter3),
                        ],
                    );
                }
            }
            return;
        }
        for row_index in row_range {
            let out_start = row_out_offsets[row_index] as usize - base;
            let tokens = token_offsets[row_index] as usize..token_offsets[row_index + 1] as usize;
            if !tokens.is_empty() {
                decode_symbol_tokens(
                    simd,
                    symbol_table,
                    payload,
                    tokens,
                    &mut out[out_start..],
                    row_len(row_out_offsets, row_index),
                );
            }
        }
    });
}

/// Decode `row_range` of a `PrefixFrame` (`Stride8Prefix` / `PrefixDictionary`) block across all
/// residual codecs.
fn decode_framed_prefix(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    row_range: Range<usize>,
    out: &mut [u8],
    prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
) {
    if row_range.len() < QUARTER_ROWS_MIN {
        decode_prefix_general_entry(prefix, row_out_offsets, residuals, row_range, out);
        return;
    }
    let decoded_in_quarters = match residuals {
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => match make_token_balanced_prefix_quarters(
            out,
            row_out_offsets,
            token_offsets,
            row_range.clone(),
        ) {
            Some(quarters) => {
                decode_prefix_symbol_batched_entry(
                    prefix,
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    row_out_offsets,
                    quarters,
                    prefix_scratch,
                );
                true
            }
            None => false,
        },
        ResidualData::Empty => {
            match make_prefix_quarters(out, row_out_offsets, row_range.clone()) {
                Some(quarters) => {
                    decode_prefix_empty_entry(prefix, row_out_offsets, quarters);
                    true
                }
                None => false,
            }
        }
        ResidualData::Radix(_) | ResidualData::Raw { .. } => {
            match make_prefix_quarters(out, row_out_offsets, row_range.clone()) {
                Some(quarters) => {
                    decode_framed_prefix_quarters(prefix, row_out_offsets, residuals, quarters);
                    patch_prefix_exceptions(
                        residuals.exceptions(),
                        prefix,
                        row_out_offsets,
                        row_range.clone(),
                        out,
                    );
                    true
                }
                None => false,
            }
        }
    };
    if !decoded_in_quarters {
        decode_prefix_general_entry(prefix, row_out_offsets, residuals, row_range, out);
    }
}

/// Decode a non-`Symbol`, non-`Empty` prefix-framed block as four row quarters (radix
/// exception rows are patched afterwards).
fn decode_framed_prefix_quarters(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    quarters: [Quarter<'_>; 4],
) {
    match residuals {
        ResidualData::Radix(radix) => {
            decode_prefix_radix_entry(prefix, radix, row_out_offsets, quarters);
        }
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => decode_prefix_raw_entry(
            prefix,
            row_out_offsets,
            byte_offsets.as_deref().expect(
                "a prefix frame strips row bytes, so Raw residuals carry their own offsets",
            ),
            payload,
            quarters,
        ),
        ResidualData::Symbol { .. } | ResidualData::Empty => {
            unreachable!("decode_framed_prefix decodes Symbol and Empty residuals itself")
        }
    }
}

/// Reusable L1-resident 4x8 KB suffix scratch buffer for 2-pass `PrefixFrame + Symbol` decoding.
pub(crate) struct PrefixDecodeScratch {
    buffers: Box<[[u8; PREFIX_SCRATCH_CAPACITY]; 4]>,
}

/// Lazy allocation slot holding a [`PrefixDecodeScratch`] workspace.
pub(crate) type PrefixDecodeScratchSlot = Option<PrefixDecodeScratch>;

impl PrefixDecodeScratch {
    /// Allocate the zeroed 32 KiB workspace directly on the heap, never as a stack temporary.
    pub(crate) fn new() -> Self {
        Self {
            buffers: vec![[0u8; PREFIX_SCRATCH_CAPACITY]; 4]
                .into_boxed_slice()
                .try_into()
                .expect("a 4-element Vec converts to a 4-element boxed array"),
        }
    }
}

thread_local! {
    /// Lazily allocated, releasable per-thread L1-resident 4x8 KB suffix scratch buffer.
    static PREFIX_SYM_SCRATCH: Cell<Option<PrefixDecodeScratch>> = const { Cell::new(None) };
}

/// Release the current thread's lazily allocated `PrefixFrame + Symbol` decode scratch buffer.
pub(crate) fn release_decode_thread_scratch() {
    crate::util::scratch::release_lazy_scratch(&PREFIX_SYM_SCRATCH);
}

fn with_prefix_decode_scratch(
    explicit: Option<&mut PrefixDecodeScratchSlot>,
    func: impl FnOnce(&mut [[u8; PREFIX_SCRATCH_CAPACITY]; 4]),
) {
    crate::util::scratch::with_lazy_scratch(
        explicit,
        &PREFIX_SYM_SCRATCH,
        PrefixDecodeScratch::new,
        |scratch| func(&mut scratch.buffers),
    );
}

/// One disjoint output quarter used by 4-quarter ILP decoders.
struct Quarter<'a> {
    rows: Range<u32>,
    /// Block byte offset of `output[0]`.
    base: u32,
    output: &'a mut [u8],
}

/// One quarter's Pass 1 symbol-decoded `scratch` and its output `buffer` for Pass 2 stitching.
struct StitchQuarter<'a> {
    scratch: &'a [u8],
    buffer: &'a mut [u8],
}

impl Quarter<'_> {
    #[inline(always)]
    fn rows(&self) -> Range<usize> {
        self.rows.start as usize..self.rows.end as usize
    }

    #[inline(always)]
    const fn base(&self) -> usize {
        self.base as usize
    }

    /// Largest row index `safe_end` in `rows.start..=rows.end` such that decoding every row in
    /// `rows.start..safe_end` leaves at least `DECODE_BUFFER_PADDING` bytes of scratch slack past
    /// `row_out_offsets[safe_end] - base` in `output`.
    #[inline(always)]
    fn safe_end(&self, row_out_offsets: &[u32]) -> usize {
        let Range { start, end } = self.rows();
        let pad = DECODE_BUFFER_PADDING as usize;
        if self.output.len() < pad {
            return start;
        }
        let limit = self.output.len() - pad;
        let base = self.base();
        let mut safe_end = end;
        while safe_end > start && row_out_offsets[safe_end] as usize - base > limit {
            safe_end -= 1;
        }
        safe_end
    }
}

/// Split `out` into four quarters at the ascending row indices `row_splits` inside `row_range`.
#[inline(always)]
fn make_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    row_range: Range<usize>,
    row_splits: [usize; 3],
) -> [Quarter<'a>; 4] {
    let [row_split1, row_split2, row_split3] = row_splits;
    assert!(
        row_range.start <= row_split1
            && row_split1 <= row_split2
            && row_split2 <= row_split3
            && row_split3 <= row_range.end,
        "quarter splits must ascend within row_range"
    );
    let base0 = row_out_offsets[row_range.start];
    let (byte_split1, byte_split2, byte_split3) = (
        row_out_offsets[row_split1],
        row_out_offsets[row_split2],
        row_out_offsets[row_split3],
    );
    let (buffer0, buffer1, buffer2, buffer3) = split_quarters(
        out,
        [
            (byte_split1 - base0) as usize,
            (byte_split2 - base0) as usize,
            (byte_split3 - base0) as usize,
        ],
    );
    // Row indices index `row_out_offsets` (one entry per row plus one), so they fit a `u32`.
    let row_bounds: [u32; 5] = [
        narrow(row_range.start),
        narrow(row_split1),
        narrow(row_split2),
        narrow(row_split3),
        narrow(row_range.end),
    ];
    [
        Quarter {
            rows: row_bounds[0]..row_bounds[1],
            base: base0,
            output: buffer0,
        },
        Quarter {
            rows: row_bounds[1]..row_bounds[2],
            base: byte_split1,
            output: buffer1,
        },
        Quarter {
            rows: row_bounds[2]..row_bounds[3],
            base: byte_split2,
            output: buffer2,
        },
        Quarter {
            rows: row_bounds[3]..row_bounds[4],
            base: byte_split3,
            output: buffer3,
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
        decode_row(row0, quarter0.base(), quarter0.output);
        decode_row(row1, quarter1.base(), quarter1.output);
        decode_row(row2, quarter2.base(), quarter2.output);
        decode_row(row3, quarter3.base(), quarter3.output);
        row0 += 1;
        row1 += 1;
        row2 += 1;
        row3 += 1;
    }
    for (range, base, buffer) in [
        (row0..quarter0.rows().end, quarter0.base(), quarter0.output),
        (row1..quarter1.rows().end, quarter1.base(), quarter1.output),
        (row2..quarter2.rows().end, quarter2.base(), quarter2.output),
        (row3..quarter3.rows().end, quarter3.base(), quarter3.output),
    ] {
        for row_index in range {
            decode_row(row_index, base, buffer);
        }
    }
}

/// Run a `Direct` per-row decoder across 4 quarters when `row_range.len() >= QUARTER_ROWS_MIN`, or
/// linearly otherwise.
#[inline(always)]
fn run_direct_rows_four_quarter(
    out: &mut [u8],
    row_out_offsets: &[u32],
    row_range: Range<usize>,
    mut decode_row: impl FnMut(usize, &mut [u8]),
) {
    let row_count = row_range.len();
    if row_count >= QUARTER_ROWS_MIN {
        let start = row_range.start;
        let quarters = make_quarters(
            out,
            row_out_offsets,
            row_range,
            [
                start + row_count / 4,
                start + row_count / 2,
                start + (row_count * 3) / 4,
            ],
        );
        run_four_quarter_rows(quarters, |row_index, base, quarter_target| {
            let local = row_out_offsets[row_index] as usize - base;
            decode_row(row_index, &mut quarter_target[local..]);
        });
    } else {
        let base = row_out_offsets[row_range.start] as usize;
        for row_index in row_range {
            let offset = row_out_offsets[row_index] as usize - base;
            decode_row(row_index, &mut out[offset..]);
        }
    }
}

/// Patch PFOR sparse radix exceptions within `row_range` after the uniform SIMD pass completes.
#[inline]
fn patch_direct_exceptions(
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    row_range: Range<usize>,
    out: &mut [u8],
) {
    if let Some(exception_table) = exceptions {
        let base = row_out_offsets[row_range.start] as usize;
        for (row_index, raw) in exception_table.iter_range(row_range) {
            let start = row_out_offsets[row_index] as usize - base;
            out[start..start + raw.len()].copy_from_slice(raw);
        }
    }
}

/// Patch PFOR sparse radix exceptions within `row_range` after a framed prefix SIMD pass
/// completes.
#[inline]
fn patch_prefix_exceptions(
    exceptions: Option<&RadixExceptions>,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    row_range: Range<usize>,
    out: &mut [u8],
) {
    if let Some(exception_table) = exceptions {
        let base = row_out_offsets[row_range.start] as usize;
        for (row_index, raw) in exception_table.iter_range(row_range) {
            let start = row_out_offsets[row_index] as usize - base + prefix.prefix_len(row_index);
            out[start..start + raw.len()].copy_from_slice(raw);
        }
    }
}

/// Whether `splits` cut `row_range` into four non-empty quarters
/// (`row_range.start < split1 < split2 < split3 < row_range.end`).
#[inline(always)]
fn splits_make_four_quarters(
    [split1, split2, split3]: [usize; 3],
    row_range: Range<usize>,
) -> bool {
    [row_range.start, split1, split2, split3, row_range.end]
        .windows(2)
        .all(|pair| pair[0] < pair[1])
}

/// Split `out` into four 8-row-aligned quarters for prefix-framed 4-quarter ILP decoders.
#[inline(always)]
fn make_prefix_quarters<'a>(
    out: &'a mut [u8],
    row_out_offsets: &[u32],
    row_range: Range<usize>,
) -> Option<[Quarter<'a>; 4]> {
    let row_count = row_range.len();
    let start = row_range.start;
    let split1 = (start + row_count / 4) & !7;
    let split2 = (start + row_count / 2) & !7;
    let split3 = (start + (row_count * 3) / 4) & !7;
    if splits_make_four_quarters([split1, split2, split3], row_range.clone()) {
        Some(make_quarters(
            out,
            row_out_offsets,
            row_range,
            [split1, split2, split3],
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
    token_offsets: &[u32],
    row_range: Range<usize>,
) -> Option<[Quarter<'a>; 4]> {
    let base_tokens = token_offsets[row_range.start] as usize;
    let total_tokens = token_offsets[row_range.end] as usize - base_tokens;
    if total_tokens >= BALANCED_QUARTER_TOKENS_MIN {
        let range_tokens = &token_offsets[row_range.start..=row_range.end];
        let split1 = (row_range.start
            + range_tokens
                .partition_point(|&offset| (offset as usize) < base_tokens + total_tokens / 4))
            & !7;
        let split2 = (row_range.start
            + range_tokens
                .partition_point(|&offset| (offset as usize) < base_tokens + total_tokens / 2))
            & !7;
        let split3 = (row_range.start
            + range_tokens
                .partition_point(|&offset| (offset as usize) < base_tokens + total_tokens * 3 / 4))
            & !7;
        if splits_make_four_quarters([split1, split2, split3], row_range.clone()) {
            return Some(make_quarters(
                out,
                row_out_offsets,
                row_range,
                [split1, split2, split3],
            ));
        }
    }
    make_prefix_quarters(out, row_out_offsets, row_range)
}

/// Zero-cost prefix writer specialized once outside hot loops by `(PrefixIndex, len_max <= 32)`.
///
/// Caller guarantees `target.len() >= row_len + 64` (provided by [`Quarter::safe_end`]) and
/// `anchors.data` has `+64B` tail padding.
pub(super) trait PrefixCursor<S: Simd>: Clone {
    fn write_prefix_fast(&mut self, simd: S, row: usize, target: &mut [u8]) -> usize;
}

/// `Stride8Prefix` cursor for `anchors.len_max <= 32`: caches one `u8x32` anchor per 8 rows.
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
        let anchor_offset = anchors.byte_offsets[0] as usize;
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
    fn write_prefix_fast(&mut self, simd: S, row: usize, target: &mut [u8]) -> usize {
        let group_index = row >> STRIDE8_ROW_SHIFT;
        if group_index != self.current_group as usize {
            self.current_group = narrow(group_index);
            let anchor_offset = self.anchors.byte_offsets[group_index] as usize;
            self.anchor_vec =
                u8x32::from_slice(simd, &self.anchors.data[anchor_offset..anchor_offset + 32]);
        }
        self.anchor_vec.store_slice(&mut target[..32]);
        usize::from(self.prefix_lens[row])
    }
}

/// `Stride8Prefix` cursor for `anchors.len_max > 32`: caches first 64B and `anchor_offset` per 8
/// rows.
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
        let anchor_offset = anchors.byte_offsets[0];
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
    fn write_prefix_fast(&mut self, simd: S, row: usize, target: &mut [u8]) -> usize {
        let group_index = row >> STRIDE8_ROW_SHIFT;
        if group_index != self.current_group as usize {
            self.current_group = narrow(group_index);
            self.anchor_offset = self.anchors.byte_offsets[group_index];
            let offset = self.anchor_offset as usize;
            self.anchor_vec0 = u8x32::from_slice(simd, &self.anchors.data[offset..offset + 32]);
            self.anchor_vec1 =
                u8x32::from_slice(simd, &self.anchors.data[offset + 32..offset + 64]);
        }
        let prefix_len = usize::from(self.prefix_lens[row]);
        if prefix_len <= 64 {
            self.anchor_vec0.store_slice(&mut target[..32]);
            if prefix_len > 32 {
                self.anchor_vec1.store_slice(&mut target[32..64]);
            }
        } else {
            target[..prefix_len].copy_from_slice(
                &self.anchors.data
                    [self.anchor_offset as usize..self.anchor_offset as usize + prefix_len],
            );
        }
        prefix_len
    }
}

/// `PrefixDictionary` cursor for `anchors.len_max <= 32`: single branchless 32B SIMD copy.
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
    fn write_prefix_fast(&mut self, simd: S, row: usize, target: &mut [u8]) -> usize {
        let anchor_id = usize::from(self.row_anchors[row]);
        let offset = self.anchors.byte_offsets[anchor_id] as usize;
        let prefix_len = self.anchors.byte_offsets[anchor_id + 1] as usize - offset;
        u8x32::from_slice(simd, &self.anchors.data[offset..offset + 32])
            .store_slice(&mut target[..32]);
        prefix_len
    }
}

/// `PrefixDictionary` cursor for `anchors.len_max > 32`: SIMD fast path up to 64B, slice copy
/// beyond.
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
    fn write_prefix_fast(&mut self, simd: S, row: usize, target: &mut [u8]) -> usize {
        let anchor_id = usize::from(self.row_anchors[row]);
        let offset = self.anchors.byte_offsets[anchor_id] as usize;
        let prefix_len = self.anchors.byte_offsets[anchor_id + 1] as usize - offset;
        if prefix_len <= 64 {
            u8x32::from_slice(simd, &self.anchors.data[offset..offset + 32])
                .store_slice(&mut target[..32]);
            if prefix_len > 32 {
                u8x32::from_slice(simd, &self.anchors.data[offset + 32..offset + 64])
                    .store_slice(&mut target[32..64]);
            }
        } else {
            target[..prefix_len].copy_from_slice(&self.anchors.data[offset..offset + prefix_len]);
        }
        prefix_len
    }
}

/// Dispatch a [`PrefixFrame`] to its specialized [`PrefixCursor`] once outside hot loops.
macro_rules! dispatch_prefix_cursor {
    ($simd:expr, $prefix:expr, |$cursor:ident| $body:expr) => {
        match &$prefix.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                if $prefix.anchors.len_max <= 32 {
                    let $cursor = Stride8Cursor32::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                } else {
                    let $cursor = Stride8CursorGeneral::new($simd, &$prefix.anchors, prefix_lens);
                    $body
                }
            }
            PrefixIndex::Dictionary { row_anchors } => {
                if $prefix.anchors.len_max <= 32 {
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

/// Match a [`ResidualData`] once outside hot loops and bind `$decode_residual` to that kind's
/// `Fn(row_index, residual_len, target)` row decoder (radix registers preloaded), so the row loop
/// in `$body` never matches on the residual kind per row. `$copy_exception` is forwarded to
/// `RadixResidual::decode_row_simd`. Callers pass `target.len() >= residual_len`; `+64B` of slack
/// keeps every kind on its SIMD store path.
macro_rules! dispatch_residual_decoder {
    (
        $simd:expr,
        $residuals:expr,
        $row_out_offsets:expr,
        $copy_exception:expr,
        |$decode_residual:ident| $body:expr
    ) => {
        match $residuals {
            $crate::block::ResidualData::Empty => {
                let $decode_residual = |_: usize, _: usize, _: &mut [u8]| {};
                $body
            }
            $crate::block::ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (byte_offsets, row_out_offsets) = (byte_offsets.as_deref(), $row_out_offsets);
                let $decode_residual =
                    move |row_index: usize, residual_len: usize, target: &mut [u8]| {
                        let (packed_start, packed_end) =
                            $crate::block::raw_row_span(byte_offsets, row_out_offsets, row_index);
                        target[..residual_len].copy_from_slice(&payload[packed_start..packed_end]);
                    };
                $body
            }
            $crate::block::ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let simd = $simd;
                match symbol_table.width() {
                    $crate::codecs::symbol::SymbolWidth::U8 => {
                        let $decode_residual =
                            move |row_index: usize, residual_len: usize, target: &mut [u8]| {
                                let token_start = token_offsets[row_index] as usize;
                                let token_end = token_offsets[row_index + 1] as usize;
                                if token_start < token_end {
                                    let compressed = &payload[token_start..token_end];
                                    if target.len() >= residual_len + 16 {
                                        symbol_table.decode_u8_single(simd, compressed, target);
                                    } else {
                                        symbol_table.finish_u8_quarter(simd, compressed, target, 0);
                                    }
                                }
                            };
                        $body
                    }
                    $crate::codecs::symbol::SymbolWidth::U12 => {
                        let $decode_residual =
                            move |row_index: usize, residual_len: usize, target: &mut [u8]| {
                                let token_start = token_offsets[row_index] as usize;
                                let token_end = token_offsets[row_index + 1] as usize;
                                if token_start < token_end {
                                    if target.len() >= residual_len + 16 {
                                        symbol_table.decode_u12_tokens_simd(
                                            simd,
                                            payload,
                                            token_start..token_end,
                                            target,
                                        );
                                    } else {
                                        symbol_table.finish_u12_quarter(
                                            simd,
                                            payload,
                                            token_start..token_end,
                                            target,
                                            0,
                                        );
                                    }
                                }
                            };
                        $body
                    }
                }
            }
            $crate::block::ResidualData::Radix(radix) => {
                $crate::block::decode::framed::dispatch_radix_decoder!(
                    $simd,
                    radix,
                    $copy_exception,
                    |$decode_residual| $body
                );
            }
        }
    };
}
pub(super) use dispatch_radix_decoder;
pub(super) use dispatch_residual_decoder;

#[inline(never)]
fn decode_prefix_empty_entry(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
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
                |_, _, _| {},
            );
        });
    });
}

#[inline(never)]
fn decode_prefix_radix_entry(
    prefix: &PrefixFrame,
    radix: &RadixResidual,
    row_out_offsets: &[u32],
    quarters: [Quarter<'_>; 4],
) {
    dispatch!(Level::new(), simd => {
        dispatch_radix_decoder!(simd, radix, ExceptionRows::CallerPatches, |decode_residual| {
            dispatch_prefix_cursor!(simd, prefix, |cursor| {
                decode_prefix_rows_four_quarter(
                    simd,
                    prefix,
                    row_out_offsets,
                    quarters,
                    cursor,
                    decode_residual,
                );
            });
        });
    });
}

#[inline(never)]
fn decode_prefix_raw_entry(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    byte_offsets: &[u32],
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
                |row_index, residual_len, residual_target| {
                    if residual_len > 0 {
                        let packed_start = byte_offsets[row_index] as usize;
                        residual_target[..residual_len]
                            .copy_from_slice(&payload[packed_start..packed_start + residual_len]);
                    }
                },
            );
        });
    });
}

/// 4-quarter row-interleaved prefix + residual decoder with hoisted [`PrefixCursor`] and
/// incremental output cursors (`position += row_len(row_out_offsets, row_index)`).
#[inline(always)]
fn decode_prefix_rows_four_quarter<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    quarters: [Quarter<'_>; 4],
    cursor: C,
    mut decode_residual: impl FnMut(usize, usize, &mut [u8]),
) {
    // One lane per quarter: its next row, that row's byte offset in the quarter's output, and the
    // row where the 4-way loop stops so every SIMD store keeps its padding slack.
    let safe_ends = quarters
        .each_ref()
        .map(|quarter| quarter.safe_end(row_out_offsets));
    let mut rows = quarters.each_ref().map(|quarter| quarter.rows().start);
    let mut byte_offsets = [0usize; 4];
    let mut cursors = [cursor.clone(), cursor.clone(), cursor.clone(), cursor];

    while (0..4).all(|lane| rows[lane] < safe_ends[lane]) {
        for lane in 0..4 {
            let (row, offset) = (rows[lane], byte_offsets[lane]);
            let output = &mut *quarters[lane].output;
            let total = row_len(row_out_offsets, row);
            let prefix_len = cursors[lane].write_prefix_fast(simd, row, &mut output[offset..]);
            decode_residual(row, total - prefix_len, &mut output[offset + prefix_len..]);
            byte_offsets[lane] += total;
            rows[lane] += 1;
        }
    }

    decode_prefix_rows_four_quarter_tail(
        simd,
        prefix,
        row_out_offsets,
        quarters,
        std::array::from_fn(|lane| (rows[lane], byte_offsets[lane])),
        decode_residual,
    );
}

/// After the 4-way loop: check each quarter's `(row, byte offset)` cursor against
/// `row_out_offsets`, then decode its remaining rows one at a time.
#[inline(always)]
fn decode_prefix_rows_four_quarter_tail<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    quarters: [Quarter<'_>; 4],
    cursors: [(usize, usize); 4],
    mut decode_residual: impl FnMut(usize, usize, &mut [u8]),
) {
    // Hand-off: the tail loops restart each quarter from `row_out_offsets`, so the incremental
    // cursors must agree with it.
    assert_quarter_handoff(
        row_out_offsets,
        cursors,
        quarters.each_ref().map(Quarter::base),
    );
    for (quarter, (start_row, _)) in quarters.into_iter().zip(cursors) {
        let base = quarter.base();
        let buffer = quarter.output;
        for row_index in start_row..quarter.rows.end as usize {
            let local = row_out_offsets[row_index] as usize - base;
            let prefix_len = copy_prefix_simd(simd, prefix, row_index, &mut buffer[local..]);
            let residual_len = row_len(row_out_offsets, row_index) - prefix_len;
            if residual_len > 0 {
                decode_residual(row_index, residual_len, &mut buffer[local + prefix_len..]);
            }
        }
    }
}

/// Find the largest batch end `batch_end` in `rows.start..=rows.end` whose total residual byte
/// length fits within [`SCRATCH_LIMIT`] (capped at `BATCH_ROWS_MAX` rows so empty-suffix batches
/// stay bounded).
#[inline(always)]
fn next_prefix_batch_end(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    rows: Range<usize>,
) -> usize {
    const BATCH_ROWS_MAX: usize = 1024;
    let Range { start, end } = rows;
    assert!(start < end, "callers only batch while rows remain");
    let limit = end.min(start + BATCH_ROWS_MAX);
    let mut accumulated = 0usize;
    let mut batch_end = start;
    match &prefix.index {
        PrefixIndex::Stride8 { prefix_lens } => {
            while batch_end < limit {
                let residual_len =
                    row_len(row_out_offsets, batch_end) - usize::from(prefix_lens[batch_end]);
                if accumulated + residual_len > SCRATCH_LIMIT {
                    break;
                }
                accumulated += residual_len;
                batch_end += 1;
            }
        }
        PrefixIndex::Dictionary { row_anchors } => {
            let anchor_offsets = &prefix.anchors.byte_offsets;
            while batch_end < limit {
                let anchor_id = usize::from(row_anchors[batch_end]);
                let prefix_len =
                    (anchor_offsets[anchor_id + 1] - anchor_offsets[anchor_id]) as usize;
                let residual_len = row_len(row_out_offsets, batch_end) - prefix_len;
                if accumulated + residual_len > SCRATCH_LIMIT {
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

/// Assert each quarter's incremental output cursor `position` matches its row's offset in
/// `row_out_offsets` (relative to the quarter's `base`) where the 4-way loop hands over to the
/// tail loop.
#[inline(always)]
fn assert_quarter_handoff(
    row_out_offsets: &[u32],
    cursors: [(usize, usize); 4],
    bases: [usize; 4],
) {
    for ((row, position), base) in cursors.into_iter().zip(bases) {
        assert_eq!(
            position,
            row_out_offsets[row] as usize - base,
            "a quarter's output cursor tracks row_out_offsets"
        );
    }
}

/// Stitch a batch of rows for one quarter: write hoisted cached prefixes and copy L1-hot decoded
/// suffixes from `quarter.scratch` into `quarter.buffer` starting at `out_offset`.
#[inline(always)]
fn stitch_prefix_batch<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    cursor: &mut C,
    row_out_offsets: &[u32],
    range: Range<usize>,
    quarter: StitchQuarter<'_>,
    mut out_offset: usize,
) -> usize {
    let StitchQuarter { scratch, buffer } = quarter;
    let mut scratch_offset = 0usize;
    for row_index in range {
        let total_row_len = row_len(row_out_offsets, row_index);
        let prefix_len = cursor.write_prefix_fast(simd, row_index, &mut buffer[out_offset..]);
        let residual_len = total_row_len - prefix_len;
        if residual_len > 0 {
            let target = &mut buffer[out_offset + prefix_len..];
            if residual_len <= 32 {
                u8x32::from_slice(simd, &scratch[scratch_offset..scratch_offset + 32])
                    .store_slice(&mut target[..32]);
            } else if residual_len <= 64 {
                u8x32::from_slice(simd, &scratch[scratch_offset..scratch_offset + 32])
                    .store_slice(&mut target[..32]);
                u8x32::from_slice(simd, &scratch[scratch_offset + 32..scratch_offset + 64])
                    .store_slice(&mut target[32..64]);
            } else {
                target[..residual_len]
                    .copy_from_slice(&scratch[scratch_offset..scratch_offset + residual_len]);
            }
            scratch_offset += residual_len;
        }
        out_offset += total_row_len;
    }
    assert!(
        scratch_offset <= SCRATCH_LIMIT,
        "next_prefix_batch_end caps a batch's residual bytes at SCRATCH_LIMIT"
    );
    out_offset
}

/// Decode one `Prefix + Symbol` row into the start of `target` and return its byte length.
#[inline(always)]
fn decode_one_prefix_symbol_row<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    row_index: usize,
    target: &mut [u8],
) -> usize {
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;
    let total_row_len = row_len(row_out_offsets, row_index);
    let prefix_len = copy_prefix_simd(simd, prefix, row_index, target);
    let tokens = token_offsets[row_index] as usize..token_offsets[row_index + 1] as usize;
    if !tokens.is_empty() {
        decode_symbol_tokens(
            simd,
            symbol_table,
            payload,
            tokens,
            &mut target[prefix_len..],
            total_row_len - prefix_len,
        );
    }
    total_row_len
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
            dispatch_prefix_cursor!(simd, prefix, |cursor| {
                decode_prefix_symbol_batched(
                    simd,
                    (prefix, cursor),
                    stream,
                    row_out_offsets,
                    quarters,
                    scratch,
                );
            });
        });
    });
}

// Flat 4-quarter unrolled SIMD batch kernel: keeping all 4 quarter cursors in one function avoids
// borrow/register splitting across the hot 2-pass loop. Only per-batch work (the two passes)
// and the post-loop tail move to helpers. The cursors stay 12 named locals: per-lane arrays (as
// in `decode_prefix_rows_four_quarter`) cost `1_LowCardEnums` `starts_with` 16-18% and `lt`
// 4-8% across regimes through code layout in three A/B runs.
#[inline(always)]
fn decode_prefix_symbol_batched<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    (prefix, cursor): (&PrefixFrame, C),
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    [quarter0, quarter1, quarter2, quarter3]: [Quarter<'_>; 4],
    scratch: &mut [[u8; PREFIX_SCRATCH_CAPACITY]; 4],
) {
    let safe_end0 = quarter0.safe_end(row_out_offsets);
    let safe_end1 = quarter1.safe_end(row_out_offsets);
    let safe_end2 = quarter2.safe_end(row_out_offsets);
    let safe_end3 = quarter3.safe_end(row_out_offsets);

    let (mut row0, mut row1, mut row2, mut row3) = (
        quarter0.rows().start,
        quarter1.rows().start,
        quarter2.rows().start,
        quarter3.rows().start,
    );
    let (mut offset0, mut offset1, mut offset2, mut offset3) = (0usize, 0usize, 0usize, 0usize);
    let mut cursors = [cursor.clone(), cursor.clone(), cursor.clone(), cursor];
    let decode_one = |row_index: usize, target: &mut [u8]| {
        decode_one_prefix_symbol_row(simd, prefix, stream, row_out_offsets, row_index, target)
    };

    while row0 < safe_end0 && row1 < safe_end1 && row2 < safe_end2 && row3 < safe_end3 {
        let batch_end0 = next_prefix_batch_end(prefix, row_out_offsets, row0..safe_end0);
        let batch_end1 = next_prefix_batch_end(prefix, row_out_offsets, row1..safe_end1);
        let batch_end2 = next_prefix_batch_end(prefix, row_out_offsets, row2..safe_end2);
        let batch_end3 = next_prefix_batch_end(prefix, row_out_offsets, row3..safe_end3);

        // Progress: `next_prefix_batch_end` returns `batch_end >= row`, so either some quarter
        // takes the single-row path below or every quarter advances to a `batch_end > row`. Batch
        // only when every quarter has a batch. The common all-batch case pays one combined test;
        // the per-quarter tests below run only when some quarter needs a single row (setting a flag
        // in each instead cost `2_SortedUrls` decode ~6%).
        let any_single_row =
            batch_end0 == row0 || batch_end1 == row1 || batch_end2 == row2 || batch_end3 == row3;
        if any_single_row {
            if batch_end0 == row0 {
                offset0 += decode_one(row0, &mut quarter0.output[offset0..]);
                row0 += 1;
            }
            if batch_end1 == row1 {
                offset1 += decode_one(row1, &mut quarter1.output[offset1..]);
                row1 += 1;
            }
            if batch_end2 == row2 {
                offset2 += decode_one(row2, &mut quarter2.output[offset2..]);
                row2 += 1;
            }
            if batch_end3 == row3 {
                offset3 += decode_one(row3, &mut quarter3.output[offset3..]);
                row3 += 1;
            }
            continue;
        }

        decode_prefix_symbol_batched_pass(
            simd,
            stream,
            row_out_offsets,
            &mut cursors,
            scratch,
            [
                (row0..batch_end0, &mut *quarter0.output, &mut offset0),
                (row1..batch_end1, &mut *quarter1.output, &mut offset1),
                (row2..batch_end2, &mut *quarter2.output, &mut offset2),
                (row3..batch_end3, &mut *quarter3.output, &mut offset3),
            ],
        );
        (row0, row1, row2, row3) = (batch_end0, batch_end1, batch_end2, batch_end3);
    }

    let [cursor0, cursor1, cursor2, cursor3] = cursors;
    decode_prefix_symbol_batched_tail(
        simd,
        prefix,
        stream,
        row_out_offsets,
        [
            (quarter0, row0, offset0, cursor0),
            (quarter1, row1, offset1, cursor1),
            (quarter2, row2, offset2, cursor2),
            (quarter3, row3, offset3, cursor3),
        ],
        &mut scratch[0],
    );
}

/// The token range of `rows` in the symbol payload.
#[inline(always)]
fn token_range(token_offsets: &[u32], rows: &Range<usize>) -> Range<usize> {
    token_offsets[rows.start] as usize..token_offsets[rows.end] as usize
}

/// Pass 1 of a 4-quarter batch: symbol-decode each quarter's `rows` residuals into its L1 scratch
/// buffer (kept non-generic over `PrefixCursor` so the symbol decoders monomorphize once).
#[inline(always)]
fn decode_symbol_four_quarter_batch<S: Simd>(
    simd: S,
    stream: SymbolStream<'_>,
    scratch: &mut [[u8; PREFIX_SCRATCH_CAPACITY]; 4],
    [rows0, rows1, rows2, rows3]: [&Range<usize>; 4],
) {
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;
    let [scratch0, scratch1, scratch2, scratch3] = scratch;
    let tokens0 = token_range(token_offsets, rows0);
    let tokens1 = token_range(token_offsets, rows1);
    let tokens2 = token_range(token_offsets, rows2);
    let tokens3 = token_range(token_offsets, rows3);

    match symbol_table.width() {
        SymbolWidth::U8 => {
            symbol_table.decode_four_quarter_u8(
                simd,
                [
                    (&payload[tokens0], scratch0),
                    (&payload[tokens1], scratch1),
                    (&payload[tokens2], scratch2),
                    (&payload[tokens3], scratch3),
                ],
            );
        }
        SymbolWidth::U12 => {
            symbol_table.decode_four_quarter_u12(
                simd,
                payload,
                [
                    (tokens0, scratch0),
                    (tokens1, scratch1),
                    (tokens2, scratch2),
                    (tokens3, scratch3),
                ],
            );
        }
    }
}

/// One batch of all four quarters: Pass 1 symbol-decodes each quarter's `rows` residuals into
/// its L1 `scratch` buffer, Pass 2 stitches prefixes (using each quarter's persisted
/// [`PrefixCursor`]) and residuals into the quarter's output at its byte offset (which it
/// advances).
#[inline(always)]
fn decode_prefix_symbol_batched_pass<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    [cursor0, cursor1, cursor2, cursor3]: &mut [C; 4],
    scratch: &mut [[u8; PREFIX_SCRATCH_CAPACITY]; 4],
    batches: [(Range<usize>, &mut [u8], &mut usize); 4],
) {
    let [
        (rows0, buffer0, offset0),
        (rows1, buffer1, offset1),
        (rows2, buffer2, offset2),
        (rows3, buffer3, offset3),
    ] = batches;
    decode_symbol_four_quarter_batch(simd, stream, scratch, [&rows0, &rows1, &rows2, &rows3]);
    let [scratch0, scratch1, scratch2, scratch3] = scratch;
    *offset0 = stitch_prefix_batch(
        simd,
        cursor0,
        row_out_offsets,
        rows0,
        StitchQuarter {
            scratch: &*scratch0,
            buffer: buffer0,
        },
        *offset0,
    );
    *offset1 = stitch_prefix_batch(
        simd,
        cursor1,
        row_out_offsets,
        rows1,
        StitchQuarter {
            scratch: &*scratch1,
            buffer: buffer1,
        },
        *offset1,
    );
    *offset2 = stitch_prefix_batch(
        simd,
        cursor2,
        row_out_offsets,
        rows2,
        StitchQuarter {
            scratch: &*scratch2,
            buffer: buffer2,
        },
        *offset2,
    );
    *offset3 = stitch_prefix_batch(
        simd,
        cursor3,
        row_out_offsets,
        rows3,
        StitchQuarter {
            scratch: &*scratch3,
            buffer: buffer3,
        },
        *offset3,
    );
}

/// After the 4-way batch loop: check each quarter's `(row, byte offset)` cursor against
/// `row_out_offsets`, keep decoding remaining rows up to `safe_end` via single-quarter L1 batches
/// (`finish_u8_quarter` / `finish_u12_quarter` + hoisted [`PrefixCursor`]), then finish the final
/// unpadded tail rows one at a time.
#[inline(always)]
fn decode_prefix_symbol_batched_tail<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    prefix: &PrefixFrame,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    quarters: [(Quarter<'_>, usize, usize, C); 4],
    quarter_scratch: &mut [u8; PREFIX_SCRATCH_CAPACITY],
) {
    // Hand-off: the incremental cursors must agree with `row_out_offsets`.
    assert_quarter_handoff(
        row_out_offsets,
        quarters
            .each_ref()
            .map(|(_, row, offset, _)| (*row, *offset)),
        quarters.each_ref().map(|(quarter, _, _, _)| quarter.base()),
    );
    for (quarter, row, out_offset, cursor) in quarters {
        decode_prefix_symbol_quarter_tail(
            simd,
            prefix,
            stream,
            row_out_offsets,
            (quarter, row, out_offset, cursor),
            quarter_scratch,
        );
    }
}

/// Finish one quarter after the 4-way batch loop: keep using single-quarter L1 batches up to
/// `safe_end`, then decode the final unpadded tail rows one at a time.
#[inline(always)]
fn decode_prefix_symbol_quarter_tail<S: Simd, C: PrefixCursor<S>>(
    simd: S,
    prefix: &PrefixFrame,
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    (quarter, mut row, mut out_offset, mut cursor): (Quarter<'_>, usize, usize, C),
    quarter_scratch: &mut [u8; PREFIX_SCRATCH_CAPACITY],
) {
    let safe_end = quarter.safe_end(row_out_offsets);
    let base = quarter.base();
    let buffer = quarter.output;
    while row < safe_end {
        let batch_end = next_prefix_batch_end(prefix, row_out_offsets, row..safe_end);
        if batch_end == row {
            out_offset += decode_one_prefix_symbol_row(
                simd,
                prefix,
                stream,
                row_out_offsets,
                row,
                &mut buffer[out_offset..],
            );
            row += 1;
            continue;
        }
        let tokens = token_range(stream.token_offsets, &(row..batch_end));
        match stream.symbol_table.width() {
            SymbolWidth::U8 => {
                stream.symbol_table.finish_u8_quarter(
                    simd,
                    &stream.payload[tokens],
                    quarter_scratch,
                    0,
                );
            }
            SymbolWidth::U12 => {
                stream.symbol_table.finish_u12_quarter(
                    simd,
                    stream.payload,
                    tokens,
                    quarter_scratch,
                    0,
                );
            }
        }
        out_offset = stitch_prefix_batch(
            simd,
            &mut cursor,
            row_out_offsets,
            row..batch_end,
            StitchQuarter {
                scratch: &*quarter_scratch,
                buffer,
            },
            out_offset,
        );
        row = batch_end;
    }
    assert_eq!(
        out_offset,
        row_out_offsets[row] as usize - base,
        "batched tail cursor tracks row_out_offsets"
    );
    for row_index in row..quarter.rows.end as usize {
        let local = row_out_offsets[row_index] as usize - base;
        decode_one_prefix_symbol_row(
            simd,
            prefix,
            stream,
            row_out_offsets,
            row_index,
            &mut buffer[local..],
        );
    }
}

#[inline(never)]
fn decode_prefix_general_entry(
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    row_range: Range<usize>,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        decode_prefix_general(simd, prefix, row_out_offsets, residuals, row_range.clone(), out);
    });
    patch_prefix_exceptions(
        residuals.exceptions(),
        prefix,
        row_out_offsets,
        row_range,
        out,
    );
}

#[inline(always)]
fn decode_prefix_general<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    row_range: Range<usize>,
    out: &mut [u8],
) {
    let base = row_out_offsets[row_range.start] as usize;
    // The caller patches PFOR exceptions in one pass after this loop.
    dispatch_residual_decoder!(
        simd,
        residuals,
        row_out_offsets,
        crate::block::radix_residual::ExceptionRows::CallerPatches,
        |decode_residual| {
            for row_index in row_range {
                let start = row_out_offsets[row_index] as usize - base;
                let prefix_len = copy_prefix_simd(simd, prefix, row_index, &mut out[start..]);
                let residual_len = row_len(row_out_offsets, row_index) - prefix_len;
                if residual_len > 0 {
                    decode_residual(row_index, residual_len, &mut out[start + prefix_len..]);
                }
            }
        }
    );
}

#[inline(always)]
pub(super) fn copy_prefix_simd<S: Simd>(
    simd: S,
    prefix: &PrefixFrame,
    row_index: usize,
    target: &mut [u8],
) -> usize {
    let (anchor_offset, prefix_len) = prefix.anchor_offset_and_len(row_index);
    if prefix_len == 0 {
        return 0;
    }
    if prefix_len <= 64 && target.len() >= 64 {
        u8x32::from_slice(
            simd,
            &prefix.anchors.data[anchor_offset..anchor_offset + 32],
        )
        .store_slice(&mut target[0..32]);
        if prefix_len > 32 {
            u8x32::from_slice(
                simd,
                &prefix.anchors.data[anchor_offset + 32..anchor_offset + 64],
            )
            .store_slice(&mut target[32..64]);
        }
    } else {
        target[..prefix_len]
            .copy_from_slice(&prefix.anchors.data[anchor_offset..anchor_offset + prefix_len]);
    }
    prefix_len
}

/// Decode the symbol tokens `tokens` (indices into `payload`'s token stream) into `target`,
/// which receives `residual_len` bytes.
#[inline(always)]
fn decode_symbol_tokens<S: Simd>(
    simd: S,
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
    residual_len: usize,
) {
    let Range {
        start: token_start,
        end: token_end,
    } = tokens;
    if target.len() >= residual_len + 16 {
        match symbol_table.width() {
            SymbolWidth::U8 => {
                symbol_table.decode_u8_single(simd, &payload[token_start..token_end], target);
            }
            SymbolWidth::U12 => {
                symbol_table.decode_u12_tokens_simd(simd, payload, token_start..token_end, target);
            }
        }
    } else {
        match symbol_table.width() {
            SymbolWidth::U8 => {
                symbol_table.finish_u8_quarter(simd, &payload[token_start..token_end], target, 0);
            }
            SymbolWidth::U12 => {
                symbol_table.finish_u12_quarter(simd, payload, token_start..token_end, target, 0);
            }
        }
    }
}
