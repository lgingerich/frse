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
fn copy_flat_entry(
    flat: &[u8],
    start: usize,
    len: usize,
    output: &mut [u8],
    write_off: u32,
) -> u32 {
    let dst = write_off as usize;
    if len <= 16 && start + 16 <= flat.len() && dst + 16 <= output.len() {
        output[dst..dst + 16].copy_from_slice(&flat[start..start + 16]);
    } else if len <= 32 && start + 32 <= flat.len() && dst + 32 <= output.len() {
        output[dst..dst + 32].copy_from_slice(&flat[start..start + 32]);
    } else if len <= 64 && start + 64 <= flat.len() && dst + 64 <= output.len() {
        output[dst..dst + 64].copy_from_slice(&flat[start..start + 64]);
    } else {
        output[dst..dst + len].copy_from_slice(&flat[start..start + len]);
    }
    write_off + narrow::<u32, _>(len)
}

#[derive(Clone, Copy)]
pub(super) struct FlatDictSlice<'a> {
    pub(super) data: &'a [u8],
    pub(super) offsets: &'a [u32],
}

/// Repeat `entry` `count` times into `dst[..entry.len() * count]` via `O(log count)` doubling.
#[inline]
pub(super) fn fill_repeated_bytes(entry: &[u8], dst: &mut [u8], count: usize) {
    let len = entry.len();
    let total = len * count;
    if total == 0 {
        return;
    }
    if len == 1 {
        dst[..total].fill(entry[0]);
        return;
    }
    dst[..len].copy_from_slice(entry);
    let mut filled = len;
    while filled < total {
        let step = filled.min(total - filled);
        dst.copy_within(0..step, filled);
        filled += step;
    }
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
    fill_repeated_bytes(entry, &mut out.output[off as usize..], count);
    let len_u32 = narrow::<u32, _>(len);
    for slot in &mut out.row_offsets[start_row + 1..start_row + 1 + count] {
        off += len_u32;
        *slot = off;
    }
    *write_off = off;
    *out_row = start_row + count;
}

pub(super) struct SmallTableData<const CAP: usize, const STRIDE: usize> {
    table: [[u8; STRIDE]; CAP],
    lens: [u8; CAP],
    all_short: bool,
}

impl<const CAP: usize, const STRIDE: usize> SmallTableData<CAP, STRIDE> {
    fn from_dict(dict: FlatDictSlice<'_>) -> Self {
        const {
            assert!(CAP.is_power_of_two());
            assert!(STRIDE < u8::MAX as usize);
        }
        let dict_count = dict.offsets.len() - 1;
        assert!(
            dict_count <= CAP,
            "SmallTableData capacity must hold dict_count"
        );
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
        Self {
            table,
            lens,
            all_short,
        }
    }

    #[inline(always)]
    fn write_short_row(&self, idx: usize, len: usize, dst: &mut [u8]) {
        if dst.len() >= STRIDE {
            dst[..STRIDE].copy_from_slice(&self.table[idx]);
        } else if len > 0 {
            dst[..len].copy_from_slice(&self.table[idx][..len]);
        }
    }

    #[inline(always)]
    fn dispatch_range<const QUAD_WIN: usize>(
        &self,
        dict: FlatDictSlice<'_>,
        ids: MiniBlockIdsView<'_>,
        range: Range<u32>,
        out: RangeOut<'_>,
    ) -> u32 {
        if self.all_short {
            self.gather_range::<QUAD_WIN, true>(dict, ids, range, out)
        } else {
            self.gather_range::<QUAD_WIN, false>(dict, ids, range, out)
        }
    }

    #[inline(always)]
    fn gather_all_short_slice<const QUAD_WIN: usize>(
        &self,
        chunk: &[u32],
        output: &mut [u8],
        row_offs: &mut [u32],
        mut write_off: u32,
    ) -> u32 {
        assert!(
            self.all_short,
            "gather_all_short_slice requires all_short table"
        );
        let mask = CAP - 1;
        // `all_short` guarantees every `self.lens[i] <= STRIDE <= STRIDE * 2 - 1`, so masking
        // is a value-preserving no-op that proves the upper bound to LLVM and elides bounds checks.
        let len_bound_mask = narrow::<u8, _>(STRIDE * 2 - 1);
        let mut dst = &mut output[write_off as usize..];
        let (quads, tail) = chunk.as_chunks::<4>();
        let (off_quads, off_tail) = row_offs.as_chunks_mut::<4>();
        for (q, oq) in quads.iter().zip(off_quads.iter_mut()) {
            let (i0, i1, i2, i3) = (
                (q[0] as usize) & mask,
                (q[1] as usize) & mask,
                (q[2] as usize) & mask,
                (q[3] as usize) & mask,
            );
            if let Some(w) = dst.first_chunk_mut::<QUAD_WIN>() {
                w[0..STRIDE].copy_from_slice(&self.table[i0]);
                let p1 = usize::from(self.lens[i0] & len_bound_mask);
                w[p1..p1 + STRIDE].copy_from_slice(&self.table[i1]);
                let p2 = p1 + usize::from(self.lens[i1] & len_bound_mask);
                w[p2..p2 + STRIDE].copy_from_slice(&self.table[i2]);
                let p3 = p2 + usize::from(self.lens[i2] & len_bound_mask);
                w[p3..p3 + STRIDE].copy_from_slice(&self.table[i3]);
                let adv = p3 + usize::from(self.lens[i3] & len_bound_mask);
                oq[0] = write_off.wrapping_add(narrow(p1));
                oq[1] = write_off.wrapping_add(narrow(p2));
                oq[2] = write_off.wrapping_add(narrow(p3));
                write_off = write_off.wrapping_add(narrow(adv));
                oq[3] = write_off;
                dst = &mut dst[adv..];
            } else {
                let (next_off, adv) = self.write_short_scalar(q, oq, dst, write_off);
                write_off = next_off;
                dst = &mut dst[adv..];
            }
        }
        self.write_short_scalar(tail, off_tail, dst, write_off).0
    }

    #[inline(always)]
    fn write_short_scalar(
        &self,
        ids: &[u32],
        offs: &mut [u32],
        mut dst: &mut [u8],
        mut write_off: u32,
    ) -> (u32, usize) {
        let mask = CAP - 1;
        let mut adv = 0usize;
        for (&id, dst_off) in ids.iter().zip(offs.iter_mut()) {
            let idx = (id as usize) & mask;
            let l = usize::from(self.lens[idx]);
            self.write_short_row(idx, l, dst);
            write_off = write_off.wrapping_add(u32::from(self.lens[idx]));
            dst = &mut dst[l..];
            adv += l;
            *dst_off = write_off;
        }
        (write_off, adv)
    }

    #[inline(always)]
    fn gather_mixed_slice(
        &self,
        dict: FlatDictSlice<'_>,
        chunk: &[u32],
        output: &mut [u8],
        row_offs: &mut [u32],
        mut write_off: u32,
    ) -> u32 {
        let mask = CAP - 1;
        for (&id, dst_off) in chunk.iter().zip(row_offs.iter_mut()) {
            let idx = (id as usize) & mask;
            let tag = self.lens[idx];
            if tag != u8::MAX {
                let l = usize::from(tag);
                let dst = write_off as usize;
                self.write_short_row(idx, l, &mut output[dst..]);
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

    fn gather_range<const QUAD_WIN: usize, const ALL_SHORT: bool>(
        &self,
        dict: FlatDictSlice<'_>,
        ids: MiniBlockIdsView<'_>,
        range: Range<u32>,
        mut out: RangeOut<'_>,
    ) -> u32 {
        const {
            assert!(STRIDE == 16 || STRIDE == 32);
            assert!(SIMD_SLOP >= STRIDE);
            // `3 * len_bound_mask + STRIDE <= QUAD_WIN` guarantees all 4 fixed-width stores stay
            // strictly inside a `QUAD_WIN`-byte window without per-row bounds checks.
            assert!(3 * (STRIDE * 2 - 1) + STRIDE <= QUAD_WIN);
        }
        let mask = CAP - 1;
        let mut write_off = 0u32;
        let mut out_row = 0usize;
        ids.for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
            IdRangeRun::Repeat { id, count } => {
                let idx = (id as usize) & mask;
                let tag = self.lens[idx];
                let entry: &[u8] = if ALL_SHORT || tag != u8::MAX {
                    &self.table[idx][..usize::from(tag)]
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
                    self.gather_all_short_slice::<QUAD_WIN>(chunk, out.output, row_offs, write_off)
                } else {
                    self.gather_mixed_slice(dict, chunk, out.output, row_offs, write_off)
                };
                out_row += chunk.len();
            }
        });
        write_off
    }
}

/// Expand `range` from an already-materialized flat `(dict.data, dict.offsets)` table using the
/// small-table / repeat-doubling gather kernels without re-decompressing `DICT_PAGE`.
pub(super) fn decode_from_flat_dict_slice(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> u32 {
    let dict_count = dict.offsets.len() - 1;
    if dict_count <= 256 && dict.data.len() <= dict_count.saturating_mul(20) {
        SmallTableData::<256, 16>::from_dict(dict).dispatch_range::<128>(dict, ids, range, out)
    } else if dict_count <= 128 && dict.data.len() <= dict_count.saturating_mul(40) {
        SmallTableData::<128, 32>::from_dict(dict).dispatch_range::<256>(dict, ids, range, out)
    } else {
        gather_from_flat_dict_general(dict, ids, range, out)
    }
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
) -> u32 {
    let range_len = (range.end - range.start) as usize;
    let dict_count = wd.dict_count() as usize;
    let ids = wd.ids_view().expect("trusted ids");
    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens().expect("trusted dict row_lens");
        if range_len >= (dict_count / 4).max(16) {
            let mut offsets = Vec::new();
            let _ = unpack_all_offsets(&dict_row_lens, dict_count, &mut offsets);
            let dict = FlatDictSlice {
                data: flat_bytes,
                offsets: &offsets,
            };
            return decode_from_flat_dict_slice(dict, ids, range, out);
        }
        return decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
            let (off, len) = dict_row_lens.offset_and_len_at(id as usize);
            let l = len as usize;
            dst[..l].copy_from_slice(&flat_bytes[off as usize..off as usize + l]);
            l
        });
    }
    let dict_page = wd.dict_page();
    if range_len >= (dict_count / 2).max(16) {
        let (mut dict_data, mut dict_offsets) = (Vec::new(), Vec::new());
        PageDecoder::new(dict_page).all(&mut dict_data, &mut dict_offsets);
        let dict = FlatDictSlice {
            data: &dict_data,
            offsets: &dict_offsets,
        };
        return decode_from_flat_dict_slice(dict, ids, range, out);
    }
    decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
        PageDecoder::new(dict_page)
            .row_into(id, dst)
            .expect("validated dict_page row")
            .expect("dict_page has no NULL rows") as usize
    })
}
