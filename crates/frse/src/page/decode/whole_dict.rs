use std::ops::Range;

use super::{PageDecoder, RangeOut, unpack_all_offsets};
use crate::codecs::mini_block::{IdRangeRun, MiniBlockIdsView};
use crate::page::repr::WholeDictPage;
use crate::util::narrow;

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
) -> ([[u8; STRIDE]; CAP], [u8; CAP]) {
    let dict_count = dict.offsets.len() - 1;
    let mut table = [[0u8; STRIDE]; CAP];
    let mut lens = [0u8; CAP];
    for i in 0..dict_count {
        let s = dict.offsets[i] as usize;
        let e = dict.offsets[i + 1] as usize;
        let l = e - s;
        if l <= STRIDE {
            table[i][..l].copy_from_slice(&dict.data[s..e]);
            lens[i] = narrow(l);
        } else {
            lens[i] = u8::MAX;
        }
    }
    (table, lens)
}

fn gather_from_small_table_range<const CAP: usize, const STRIDE: usize>(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    mut out: RangeOut<'_>,
) -> u32 {
    let (table, lens) = build_small_table::<CAP, STRIDE>(dict);
    let mask = CAP - 1;
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    let out_len = out.output.len();
    ids.for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
        IdRangeRun::Repeat { id, count } => {
            let idx = (id as usize) & mask;
            let tag = lens[idx];
            let entry: &[u8] = if tag != u8::MAX {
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
            for (&id, dst_off) in chunk.iter().zip(row_offs.iter_mut()) {
                let idx = (id as usize) & mask;
                let tag = lens[idx];
                if tag != u8::MAX {
                    let l = usize::from(tag);
                    if l > 0 {
                        let dst = write_off as usize;
                        if dst + STRIDE <= out_len {
                            out.output[dst..dst + STRIDE].copy_from_slice(&table[idx]);
                        } else {
                            out.output[dst..dst + l].copy_from_slice(&table[idx][..l]);
                        }
                        write_off += u32::from(tag);
                    }
                } else {
                    let s = dict.offsets[idx] as usize;
                    let e = dict.offsets[idx + 1] as usize;
                    write_off = copy_flat_entry(dict.data, s, e - s, out.output, write_off);
                }
                *dst_off = write_off;
            }
            out_row += chunk.len();
        }
    });
    write_off
}

fn gather_from_flat_dict_range(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    out: RangeOut<'_>,
) -> u32 {
    let dict_count = dict.offsets.len().saturating_sub(1);
    if dict_count <= 256 && dict.data.len() <= dict_count.saturating_mul(20) {
        return gather_from_small_table_range::<256, 16>(dict, ids, range, out);
    }
    if dict_count <= 128 && dict.data.len() <= dict_count.saturating_mul(40) {
        return gather_from_small_table_range::<128, 32>(dict, ids, range, out);
    }
    gather_from_flat_dict_general(dict, ids, range, out)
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
    let dict_count = wd.dict_count() as usize;
    let ids = wd.ids_view().expect("trusted ids");
    let range_len = (range.end - range.start) as usize;

    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens().expect("trusted dict row_lens");
        if range_len >= (dict_count / 4).max(16) {
            let mut offsets = Vec::new();
            let _ = unpack_all_offsets(&dict_row_lens, dict_count, &mut offsets);
            return gather_from_flat_dict_range(
                FlatDictSlice {
                    data: flat_bytes,
                    offsets: &offsets,
                },
                ids,
                range,
                out,
            );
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
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        PageDecoder::new(dict_page).all(&mut dict_data, &mut dict_offsets);
        return gather_from_flat_dict_range(
            FlatDictSlice {
                data: &dict_data,
                offsets: &dict_offsets,
            },
            ids,
            range,
            out,
        );
    }

    decode_whole_dict_sparse_range(ids, range, out, |id, dst| {
        PageDecoder::new(dict_page)
            .row_into(id, dst)
            .expect("validated dict_page row")
            .expect("dict_page has no NULL rows") as usize
    })
}
