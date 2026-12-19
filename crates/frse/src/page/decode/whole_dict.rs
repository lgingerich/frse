use std::ops::Range;

use super::{PageDecoder, RangeOut, unpack_all_offsets};
use crate::codecs::mini_block::{IdRangeRun, MiniBlockIdsView};
use crate::page::repr::WholeDictPage;
use crate::util::narrow;
use crate::util::slop::SIMD_SLOP;

// ================================================================================================
// WholeDictionary range & gather decoders
// ================================================================================================

#[inline(always)]
pub(super) fn copy_flat_entry(
    flat: &[u8],
    start: usize,
    len: usize,
    output: &mut [u8],
    write_off: u32,
) -> u32 {
    let dst = write_off as usize;
    if len <= 16 && start + 16 <= flat.len() && dst + 16 <= output.len() {
        output[dst..dst + 16].copy_from_slice(&flat[start..start + 16]);
        return write_off + narrow::<u32, _>(len);
    }
    if len <= 32 && start + 32 <= flat.len() && dst + 32 <= output.len() {
        output[dst..dst + 32].copy_from_slice(&flat[start..start + 32]);
        return write_off + narrow::<u32, _>(len);
    }
    if len <= 64 && start + 64 <= flat.len() && dst + 64 <= output.len() {
        output[dst..dst + 64].copy_from_slice(&flat[start..start + 64]);
        return write_off + narrow::<u32, _>(len);
    }
    output[dst..dst + len].copy_from_slice(&flat[start..start + len]);
    write_off + narrow::<u32, _>(len)
}

#[derive(Clone, Copy)]
pub(super) struct FlatDictSlice<'a> {
    pub(super) data: &'a [u8],
    pub(super) offsets: &'a [u32],
}

#[inline(always)]
fn fill_repeated_entry(
    entry: &[u8],
    count: usize,
    out: &mut RangeOut<'_>,
    write_off: &mut u32,
    out_row: &mut usize,
) {
    let len = entry.len();
    let start_row = *out_row;
    let mut off = *write_off;
    if len == 0 {
        out.row_offsets[start_row + 1..start_row + 1 + count].fill(off);
        *out_row = start_row + count;
        return;
    }
    let dst_start = off as usize;
    let total_bytes = len * count;
    let end = dst_start + total_bytes;
    let out_len = out.output.len();
    if len == 1 {
        out.output[dst_start..end].fill(entry[0]);
    } else if len <= 16 {
        let copies = 16 / len;
        let stride = copies * len;
        let mut buf = [0u8; 16];
        for c in 0..copies {
            buf[c * len..(c + 1) * len].copy_from_slice(entry);
        }
        let mut pos = dst_start;
        while pos < end && pos + 16 <= out_len {
            out.output[pos..pos + 16].copy_from_slice(&buf);
            pos += stride;
        }
        while pos < end {
            out.output[pos..pos + len].copy_from_slice(entry);
            pos += len;
        }
    } else if len <= 32 {
        let mut buf = [0u8; 32];
        buf[..len].copy_from_slice(entry);
        let mut pos = dst_start;
        while pos < end && pos + 32 <= out_len {
            out.output[pos..pos + 32].copy_from_slice(&buf);
            pos += len;
        }
        while pos < end {
            out.output[pos..pos + len].copy_from_slice(entry);
            pos += len;
        }
    } else {
        // Seed the first copy, then double via `copy_within` (O(log count) memcpys at memory BW).
        out.output[dst_start..dst_start + len].copy_from_slice(entry);
        let mut filled = len;
        while filled < total_bytes {
            let step = filled.min(total_bytes - filled);
            out.output
                .copy_within(dst_start..dst_start + step, dst_start + filled);
            filled += step;
        }
    }
    let len_u32 = narrow::<u32, _>(len);
    for slot in &mut out.row_offsets[start_row + 1..start_row + 1 + count] {
        off += len_u32;
        *slot = off;
    }
    *write_off = off;
    *out_row = start_row + count;
}

pub(super) fn build_small_table<const CAP: usize, const STRIDE: usize>(
    dict: FlatDictSlice<'_>,
) -> ([[u8; STRIDE]; CAP], [u8; CAP], bool) {
    let dict_count = dict.offsets.len() - 1;
    let mut table = [[0u8; STRIDE]; CAP];
    let mut lens = [0u8; CAP];
    let mut all_short = true;
    for i in 0..dict_count {
        let s = dict.offsets[i] as usize;
        let e = dict.offsets[i + 1] as usize;
        let l = e - s;
        if l <= STRIDE {
            table[i][..l].copy_from_slice(&dict.data[s..e]);
            lens[i] = narrow(l);
        } else {
            lens[i] = u8::MAX;
            all_short = false;
        }
    }
    (table, lens, all_short)
}

enum DictBacking<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl DictBacking<'_> {
    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v,
        }
    }
}

enum SmallDictTable {
    None,
    Table16 {
        table: [[u8; 16]; 256],
        lens: [u8; 256],
        all_short: bool,
    },
    Table32 {
        table: [[u8; 32]; 128],
        lens: [u8; 128],
        all_short: bool,
    },
}

impl SmallDictTable {
    fn from_dict(dict: FlatDictSlice<'_>) -> Self {
        let dict_count = dict.offsets.len() - 1;
        if dict_count <= 256 && dict.data.len() <= dict_count.saturating_mul(20) {
            let (table, lens, all_short) = build_small_table::<256, 16>(dict);
            Self::Table16 {
                table,
                lens,
                all_short,
            }
        } else if dict_count <= 128 && dict.data.len() <= dict_count.saturating_mul(40) {
            let (table, lens, all_short) = build_small_table::<128, 32>(dict);
            Self::Table32 {
                table,
                lens,
                all_short,
            }
        } else {
            Self::None
        }
    }

    #[inline]
    fn decode_range(
        &self,
        dict: FlatDictSlice<'_>,
        ids: MiniBlockIdsView<'_>,
        range: Range<u32>,
        out: RangeOut<'_>,
        exact_bytes: usize,
    ) -> u32 {
        let has_slop = out.output.len() >= exact_bytes.saturating_add(SIMD_SLOP);
        match self {
            Self::Table16 {
                table,
                lens,
                all_short,
            } => dispatch_small_table::<256, 16, 128>(
                dict,
                (table, lens),
                (*all_short, has_slop),
                ids,
                (range, exact_bytes),
                out,
            ),
            Self::Table32 {
                table,
                lens,
                all_short,
            } => dispatch_small_table::<128, 32, 256>(
                dict,
                (table, lens),
                (*all_short, has_slop),
                ids,
                (range, exact_bytes),
                out,
            ),
            Self::None => gather_from_flat_dict_general(dict, ids, range, out),
        }
    }
}

/// Expand `range` from an already-materialized flat `(dict.data, dict.offsets)` table using the
/// small-table / repeat-doubling gather kernels without re-decompressing `DICT_PAGE`.
pub(super) fn decode_from_flat_dict_slice(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
    exact_bytes: usize,
) -> u32 {
    let small = SmallDictTable::from_dict(dict);
    small.decode_range(dict, ids, range, out, exact_bytes)
}

/// Hoisted `WholeDictionary` decode state (unpacked offsets / materialized compressed dictionary
/// plus optional 4 KiB L1D small-entry table), built once and reused across tiled range/view
/// decodes instead of rebuilding per tile.
pub(super) struct PreparedWholeDict<'a> {
    ids: MiniBlockIdsView<'a>,
    backing: DictBacking<'a>,
    offsets: Vec<u32>,
    small: SmallDictTable,
}

impl<'a> PreparedWholeDict<'a> {
    pub(super) fn try_prepare(wd: WholeDictPage<'a>, total_rows: usize) -> Option<Self> {
        let dict_count = wd.dict_count() as usize;
        let ids = wd.ids_view().expect("trusted ids");
        let (backing, offsets) = if let (Some(flat_bytes), _) = wd.flat_payload() {
            if total_rows < (dict_count / 4).max(16) {
                return None;
            }
            let dict_row_lens = wd.dict_row_lens().expect("trusted dict row_lens");
            let mut offsets = Vec::new();
            let _ = unpack_all_offsets(&dict_row_lens, dict_count, &mut offsets);
            (DictBacking::Borrowed(flat_bytes), offsets)
        } else {
            if total_rows < (dict_count / 2).max(16) {
                return None;
            }
            let mut dict_data = Vec::new();
            let mut dict_offsets = Vec::new();
            PageDecoder::new(wd.dict_page()).all(&mut dict_data, &mut dict_offsets);
            (DictBacking::Owned(dict_data), dict_offsets)
        };
        let dict = FlatDictSlice {
            data: backing.as_slice(),
            offsets: &offsets,
        };
        let small = SmallDictTable::from_dict(dict);
        Some(Self {
            ids,
            backing,
            offsets,
            small,
        })
    }

    #[inline]
    pub(super) fn range_byte_len(&self, range: Range<u32>) -> usize {
        let offsets = &self.offsets;
        let mut total = 0usize;
        self.ids
            .for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
                IdRangeRun::Repeat { id, count } => {
                    let i = id as usize;
                    let len = (offsets[i + 1] - offsets[i]) as usize;
                    total += len * count;
                }
                IdRangeRun::Slice(chunk) => {
                    for &id in chunk {
                        let i = id as usize;
                        total += (offsets[i + 1] - offsets[i]) as usize;
                    }
                }
            });
        total
    }

    #[inline]
    pub(super) fn decode_range(
        &self,
        range: Range<u32>,
        out: RangeOut<'_>,
        exact_bytes: usize,
    ) -> u32 {
        let dict = FlatDictSlice {
            data: self.backing.as_slice(),
            offsets: &self.offsets,
        };
        self.small
            .decode_range(dict, self.ids, range, out, exact_bytes)
    }
}

#[inline(always)]
fn dispatch_small_table<const CAP: usize, const STRIDE: usize, const QUAD_WIN: usize>(
    dict: FlatDictSlice<'_>,
    table_lens: (&[[u8; STRIDE]; CAP], &[u8; CAP]),
    (all_short, has_slop): (bool, bool),
    ids: MiniBlockIdsView<'_>,
    range_bytes: (Range<u32>, usize),
    out: RangeOut<'_>,
) -> u32 {
    match (all_short, has_slop) {
        (true, true) => gather_from_small_table_range::<CAP, STRIDE, QUAD_WIN, true, true>(
            dict,
            table_lens,
            ids,
            range_bytes,
            out,
        ),
        (true, false) => gather_from_small_table_range::<CAP, STRIDE, QUAD_WIN, true, false>(
            dict,
            table_lens,
            ids,
            range_bytes,
            out,
        ),
        (false, true) => gather_from_small_table_range::<CAP, STRIDE, QUAD_WIN, false, true>(
            dict,
            table_lens,
            ids,
            range_bytes,
            out,
        ),
        (false, false) => gather_from_small_table_range::<CAP, STRIDE, QUAD_WIN, false, false>(
            dict,
            table_lens,
            ids,
            range_bytes,
            out,
        ),
    }
}

#[inline(always)]
fn write_short_row<const CAP: usize, const STRIDE: usize, const HAS_SLOP: bool>(
    table: &[[u8; STRIDE]; CAP],
    idx: usize,
    len: usize,
    dst: &mut [u8],
) {
    if HAS_SLOP || dst.len() >= STRIDE {
        dst[..STRIDE].copy_from_slice(&table[idx]);
    } else if len > 0 {
        dst[..len].copy_from_slice(&table[idx][..len]);
    }
}

#[inline(always)]
fn gather_small_table_all_short_slice<
    const CAP: usize,
    const STRIDE: usize,
    const QUAD_WIN: usize,
    const HAS_SLOP: bool,
>(
    (table, lens): (&[[u8; STRIDE]; CAP], &[u8; CAP]),
    chunk: &[u32],
    output: &mut [u8],
    row_offs: &mut [u32],
    mut write_off: u32,
) -> u32 {
    let mask = CAP - 1;
    let len_bound_mask = narrow::<u8, _>(STRIDE * 2 - 1);
    let mut dst = &mut output[write_off as usize..];
    let (quads, tail) = chunk.as_chunks::<4>();
    let (off_quads, off_tail) = row_offs.as_chunks_mut::<4>();
    for (q, oq) in quads.iter().zip(off_quads.iter_mut()) {
        let i0 = (q[0] as usize) & mask;
        let i1 = (q[1] as usize) & mask;
        let i2 = (q[2] as usize) & mask;
        let i3 = (q[3] as usize) & mask;
        if let Some(w) = dst.first_chunk_mut::<QUAD_WIN>() {
            w[0..STRIDE].copy_from_slice(&table[i0]);
            let p1 = usize::from(lens[i0] & len_bound_mask);
            w[p1..p1 + STRIDE].copy_from_slice(&table[i1]);
            let p2 = p1 + usize::from(lens[i1] & len_bound_mask);
            w[p2..p2 + STRIDE].copy_from_slice(&table[i2]);
            let p3 = p2 + usize::from(lens[i2] & len_bound_mask);
            w[p3..p3 + STRIDE].copy_from_slice(&table[i3]);
            let adv = p3 + usize::from(lens[i3] & len_bound_mask);
            oq[0] = write_off.wrapping_add(narrow(p1));
            oq[1] = write_off.wrapping_add(narrow(p2));
            oq[2] = write_off.wrapping_add(narrow(p3));
            write_off = write_off.wrapping_add(narrow(adv));
            oq[3] = write_off;
            dst = &mut dst[adv..];
        } else {
            for (&id, dst_off) in q.iter().zip(oq.iter_mut()) {
                let idx = (id as usize) & mask;
                let l = usize::from(lens[idx]);
                write_short_row::<CAP, STRIDE, HAS_SLOP>(table, idx, l, dst);
                write_off = write_off.wrapping_add(u32::from(lens[idx]));
                dst = &mut dst[l..];
                *dst_off = write_off;
            }
        }
    }
    for (&id, dst_off) in tail.iter().zip(off_tail.iter_mut()) {
        let idx = (id as usize) & mask;
        let l = usize::from(lens[idx]);
        write_short_row::<CAP, STRIDE, HAS_SLOP>(table, idx, l, dst);
        write_off = write_off.wrapping_add(u32::from(lens[idx]));
        dst = &mut dst[l..];
        *dst_off = write_off;
    }
    write_off
}

#[inline(always)]
fn gather_small_table_mixed_slice<const CAP: usize, const STRIDE: usize, const HAS_SLOP: bool>(
    dict: FlatDictSlice<'_>,
    (table, lens): (&[[u8; STRIDE]; CAP], &[u8; CAP]),
    chunk: &[u32],
    output: &mut [u8],
    row_offs: &mut [u32],
    mut write_off: u32,
) -> u32 {
    let mask = CAP - 1;
    for (&id, dst_off) in chunk.iter().zip(row_offs.iter_mut()) {
        let idx = (id as usize) & mask;
        let tag = lens[idx];
        if tag != u8::MAX {
            let l = usize::from(tag);
            let dst = write_off as usize;
            write_short_row::<CAP, STRIDE, HAS_SLOP>(table, idx, l, &mut output[dst..]);
            write_off = write_off.wrapping_add(u32::from(tag));
        } else {
            let s = dict.offsets[idx] as usize;
            let e = dict.offsets[idx + 1] as usize;
            write_off = copy_flat_entry(dict.data, s, e - s, output, write_off);
        }
        *dst_off = write_off;
    }
    write_off
}

fn gather_from_small_table_range<
    const CAP: usize,
    const STRIDE: usize,
    const QUAD_WIN: usize,
    const ALL_SHORT: bool,
    const HAS_SLOP: bool,
>(
    dict: FlatDictSlice<'_>,
    (table, lens): (&[[u8; STRIDE]; CAP], &[u8; CAP]),
    ids: MiniBlockIdsView<'_>,
    (range, exact_bytes): (Range<u32>, usize),
    mut out: RangeOut<'_>,
) -> u32 {
    const {
        assert!(STRIDE == 16 || STRIDE == 32);
        assert!(SIMD_SLOP >= STRIDE);
        // `3 * len_bound_mask + STRIDE <= QUAD_WIN` guarantees all 4 fixed-width stores stay
        // strictly inside a `QUAD_WIN`-byte window without per-row bounds checks.
        assert!(3 * (STRIDE * 2 - 1) + STRIDE <= QUAD_WIN);
    }
    if HAS_SLOP {
        assert!(
            out.output.len() >= exact_bytes + SIMD_SLOP,
            "slop-backed WholeDict output must carry SIMD_SLOP trailing headroom"
        );
    }
    let mask = CAP - 1;
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    ids.for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
        IdRangeRun::Repeat { id, count } => {
            let idx = (id as usize) & mask;
            let tag = lens[idx];
            let entry: &[u8] = if ALL_SHORT || tag != u8::MAX {
                &table[idx][..usize::from(tag)]
            } else {
                let s = dict.offsets[idx] as usize;
                let e = dict.offsets[idx + 1] as usize;
                &dict.data[s..e]
            };
            fill_repeated_entry(entry, count, &mut out, &mut write_off, &mut out_row);
        }
        IdRangeRun::Slice(chunk) => {
            let row_offs = &mut out.row_offsets[out_row + 1..out_row + 1 + chunk.len()];
            write_off = if ALL_SHORT {
                gather_small_table_all_short_slice::<CAP, STRIDE, QUAD_WIN, HAS_SLOP>(
                    (table, lens),
                    chunk,
                    out.output,
                    row_offs,
                    write_off,
                )
            } else {
                gather_small_table_mixed_slice::<CAP, STRIDE, HAS_SLOP>(
                    dict,
                    (table, lens),
                    chunk,
                    out.output,
                    row_offs,
                    write_off,
                )
            };
            out_row += chunk.len();
        }
    });
    write_off
}

fn gather_from_flat_dict_general(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    mut out: RangeOut<'_>,
) -> u32 {
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    ids.for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
        IdRangeRun::Repeat { id, count } => {
            let s = dict.offsets[id as usize] as usize;
            let e = dict.offsets[id as usize + 1] as usize;
            fill_repeated_entry(
                &dict.data[s..e],
                count,
                &mut out,
                &mut write_off,
                &mut out_row,
            );
        }
        IdRangeRun::Slice(chunk) => {
            let row_offs = &mut out.row_offsets[out_row + 1..out_row + 1 + chunk.len()];
            for (&id, dst_off) in chunk.iter().zip(row_offs.iter_mut()) {
                let s = dict.offsets[id as usize] as usize;
                let e = dict.offsets[id as usize + 1] as usize;
                let len = e - s;
                if len > 0 {
                    write_off = copy_flat_entry(dict.data, s, len, out.output, write_off);
                }
                *dst_off = write_off;
            }
            out_row += chunk.len();
        }
    });
    write_off
}

fn decode_whole_dict_sparse_range(
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
    mut write_entry: impl FnMut(u32, &mut [u8]) -> usize,
) -> u32 {
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    ids.for_each_range_chunk(range.start as usize..range.end as usize, |chunk| {
        for &id in chunk {
            write_off += write_entry(id, &mut out.output[write_off..]);
            out_row += 1;
            out.row_offsets[out_row] = narrow(write_off);
        }
    });
    narrow(write_off)
}

pub(super) fn decode_whole_dictionary_range(
    wd: WholeDictPage<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
    exact_bytes: usize,
) -> u32 {
    let range_len = (range.end - range.start) as usize;
    if let Some(prepared) = PreparedWholeDict::try_prepare(wd, range_len) {
        return prepared.decode_range(range, out, exact_bytes);
    }
    let ids = wd.ids_view().expect("trusted ids");
    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens().expect("trusted dict row_lens");
        return decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
            let (off, len) = dict_row_lens.offset_and_len_at(id as usize);
            let l = len as usize;
            dst[..l].copy_from_slice(&flat_bytes[off as usize..off as usize + l]);
            l
        });
    }

    let dict_page = wd.dict_page();
    decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
        PageDecoder::new(dict_page)
            .row_into(id, dst)
            .expect("validated dict_page row")
            .expect("dict_page has no NULL rows") as usize
    })
}
